/* Child process-tree regular-file write & storage I/O progress probe for `cerno_exec`. */

typedef struct {
    int has_reg_file;
    uint64_t max_mtime_ns;
    uint64_t total_bytes;
    uint64_t io_write_bytes;
    char writer_comm[32];
    char writer_path[64];
} CernoFileIoSample;

static void cerno_read_pid_comm(pid_t p, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    out[0] = '\0';
    if (p <= 0) return;
    char cpath[64];
    snprintf(cpath, sizeof(cpath), "/proc/%d/comm", (int)p);
    int fd = open(cpath, O_RDONLY);
    if (fd < 0) return;
    ssize_t n = read(fd, out, out_cap - 1);
    close(fd);
    if (n <= 0) {
        out[0] = '\0';
        return;
    }
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r' || out[n - 1] == ' ')) --n;
    out[n] = '\0';
}

static int cerno_fdinfo_is_writable(pid_t p, const char *fd_name) {
    char ipath[320];
    int n = snprintf(ipath, sizeof(ipath), "/proc/%d/fdinfo/%s", (int)p, fd_name);
    if (n <= 0 || (size_t)n >= sizeof(ipath)) return 0;
    int fd = open(ipath, O_RDONLY);
    if (fd < 0) return 0;
    char buf[256];
    ssize_t rn = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (rn <= 0) return 0;
    buf[rn] = '\0';
    const char *fp = strstr(buf, "flags:");
    if (!fp) return 0;
    fp += 6;
    while (*fp == ' ' || *fp == '\t') fp++;
    unsigned long fl = strtoul(fp, NULL, 8);
    return ((fl & (unsigned long)O_ACCMODE) != (unsigned long)O_RDONLY) ? 1 : 0;
}

static void cerno_extract_path_basename(const char *full_path, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return;
    out[0] = '\0';
    if (!full_path || !*full_path) return;
    static const char del_sfx[] = " (deleted)";
    const size_t del_len = sizeof(del_sfx) - 1;
    size_t len = strlen(full_path);
    if (len > del_len && strcmp(full_path + len - del_len, del_sfx) == 0) {
        len -= del_len;
    }
    const char *base = full_path;
    for (size_t i = 0; i < len; ++i) {
        if (full_path[i] == '/') base = full_path + i + 1;
    }
    size_t blen = (size_t)((full_path + len) - base);
    if (blen >= out_cap) {
        blen = out_cap - 1;
        while (blen > 0 && (((unsigned char)base[blen] & 0xC0u) == 0x80u)) {
            blen--;
        }
    }
    memcpy(out, base, blen);
    out[blen] = '\0';
}

static uint64_t cerno_read_pid_io_write_bytes(pid_t p) {
    if (p <= 0) return 0;
    char iopath[64];
    snprintf(iopath, sizeof(iopath), "/proc/%d/io", (int)p);
    int fd = open(iopath, O_RDONLY);
    if (fd < 0) return 0;
    char buf[512];
    ssize_t rn = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (rn <= 0) return 0;
    buf[rn] = '\0';
    const char *wp = strstr(buf, "write_bytes:");
    if (!wp) return 0;
    wp += 12;
    while (*wp == ' ' || *wp == '\t') wp++;
    return (uint64_t)strtoull(wp, NULL, 10);
}

/*
 * Scan `tree_pids` for open writable regular files (`S_ISREG` + `O_WRONLY`/`O_RDWR`,
 * excluding `/dev/`, `/proc/`, `/sys/`) and storage-layer `/proc/<pid>/io` `write_bytes`.
 * Bounded to 256 FDs per PID, 2048 FDs total, and 64 deduplicated `(st_dev, st_ino)` files.
 */
static void cerno_probe_tree_file_writes(const pid_t *tree_pids, int n_tree, CernoFileIoSample *out) {
    memset(out, 0, sizeof(*out));
    if (!tree_pids || n_tree <= 0) return;

    dev_t seen_dev[64];
    ino_t seen_ino[64];
    int n_seen = 0;
    int total_fds_checked = 0;
    pid_t best_reg_pid = 0;
    uint64_t best_reg_mtime = 0;
    uint64_t best_reg_size = 0;
    char best_reg_target[256];
    best_reg_target[0] = '\0';

    pid_t best_io_pid = 0;
    uint64_t best_io_bytes = 0;

    for (int i = 0; i < n_tree; ++i) {
        pid_t p = tree_pids[i];
        if (p <= 0) continue;

        uint64_t p_wb = cerno_read_pid_io_write_bytes(p);
        out->io_write_bytes += p_wb;
        if (p_wb > best_io_bytes) {
            best_io_bytes = p_wb;
            best_io_pid = p;
        }

        if (total_fds_checked >= 2048) continue;
        char fddir[64];
        snprintf(fddir, sizeof(fddir), "/proc/%d/fd", (int)p);
        DIR *d = opendir(fddir);
        if (!d) continue;
        struct dirent *de;
        int pid_fds = 0;
        while ((de = readdir(d)) != NULL && pid_fds < 256 && total_fds_checked < 2048) {
            if (de->d_name[0] == '.') continue;
            pid_fds++;
            total_fds_checked++;

            char lp[320];
            int ln = snprintf(lp, sizeof(lp), "/proc/%d/fd/%s", (int)p, de->d_name);
            if (ln <= 0 || (size_t)ln >= sizeof(lp)) continue;

            char tgt[256];
            ssize_t tn = readlink(lp, tgt, sizeof(tgt) - 1);
            if (tn <= 0) continue;
            tgt[tn] = '\0';
            if (tgt[0] != '/' ||
                strncmp(tgt, "/dev/", 5) == 0 ||
                strncmp(tgt, "/proc/", 6) == 0 ||
                strncmp(tgt, "/sys/", 5) == 0) {
                continue;
            }
            if (!cerno_fdinfo_is_writable(p, de->d_name)) continue;

            struct stat st;
            if (stat(lp, &st) != 0 || !S_ISREG(st.st_mode)) continue;

            uint64_t mtime_ns = (st.st_mtim.tv_sec > 0)
                ? ((uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec)
                : 0ULL;
            uint64_t fsize = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;

            int dup = 0;
            for (int k = 0; k < n_seen; ++k) {
                if (seen_dev[k] == st.st_dev && seen_ino[k] == st.st_ino) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                if (n_seen < 64) {
                    seen_dev[n_seen] = st.st_dev;
                    seen_ino[n_seen] = st.st_ino;
                    n_seen++;
                }
                out->total_bytes += fsize;
            }
            out->has_reg_file = 1;
            if (mtime_ns > out->max_mtime_ns) out->max_mtime_ns = mtime_ns;
            if (best_reg_pid == 0 || mtime_ns > best_reg_mtime ||
                (mtime_ns == best_reg_mtime && fsize > best_reg_size)) {
                best_reg_pid = p;
                best_reg_mtime = mtime_ns;
                best_reg_size = fsize;
                snprintf(best_reg_target, sizeof(best_reg_target), "%s", tgt);
            }
        }
        closedir(d);
    }

    if (best_reg_pid > 0) {
        cerno_read_pid_comm(best_reg_pid, out->writer_comm, sizeof(out->writer_comm));
        cerno_extract_path_basename(best_reg_target, out->writer_path, sizeof(out->writer_path));
    } else if (best_io_pid > 0) {
        cerno_read_pid_comm(best_io_pid, out->writer_comm, sizeof(out->writer_comm));
    }
}

/*
 * Secure, TOCTOU-safe per-user delegation from system /usr/bin/bash to
 * <pw_dir>/.local/bin/cerno and <pw_dir>/.local/share/cerno/models/.
 *
 * Security invariants:
 *   - Never runs for root, setuid/setgid, AT_SECURE, or processes with non-zero
 *     Linux capabilities (CapEff / CapPrm / CapAmb in /proc/self/status).
 *   - Under system /usr/bin/bash (and strict `cerno-bash-delegate`), resolves home
 *     strictly from getpwuid(geteuid())->pw_dir (never $HOME or runtime env overrides).
 *   - Walks every directory and target file via openat(..., O_NOFOLLOW | O_CLOEXEC),
 *     requiring st_uid == geteuid() and !(st_mode & 0022) (OpenSSH StrictModes parity).
 *   - Requires BOTH the `cerno-bash-delegate -> cerno` symlink AND the embedded
 *     `CERNO_DELEGATE_ABI=v1` marker inside the opened executable fd so older user
 *     binaries (even with a leftover symlink) fall back cleanly.
 *   - Executes the verified binary via fexecve(exe_fd, ...) to eliminate exec TOCTOU;
 *     any failure falls back cleanly to built-in /usr/bin/bash wrapping.
 */

static const char CERNO_DELEGATE_ABI_MARKER[] = "CERNO_DELEGATE_ABI=v1";

static int cerno_cap_line_is_nonzero(const char *buf, const char *key) {
    const char *p = strstr(buf, key);
    if (!p) return 1; /* fail closed if kernel status field is missing */
    p += strlen(key);
    while (*p == ' ' || *p == '\t') p++;
    int saw_hex = 0;
    while (isxdigit((unsigned char)*p)) {
        saw_hex = 1;
        if (*p != '0') return 1;
        p++;
    }
    return !saw_hex;
}

static int cerno_proc_has_linux_caps(void) {
    int fd = open("/proc/self/status", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 1; /* fail closed when /proc/self/status is unavailable */
    char buf[4096];
    ssize_t n = 0;
    while (n < (ssize_t)sizeof(buf) - 1) {
        ssize_t r = read(fd, buf + n, sizeof(buf) - 1 - (size_t)n);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return 1;
        }
        if (r == 0) break;
        n += r;
    }
    close(fd);
    if (n <= 0) return 1;
    buf[n] = '\0';
    if (cerno_cap_line_is_nonzero(buf, "CapEff:")) return 1;
    if (cerno_cap_line_is_nonzero(buf, "CapPrm:")) return 1;
    /* CapAmb is present on Linux >= 4.3; if present it must be all zeros. */
    if (strstr(buf, "CapAmb:") != NULL && cerno_cap_line_is_nonzero(buf, "CapAmb:")) return 1;
    return 0;
}

static int cerno_fd_has_delegate_abi_marker(int fd, size_t file_size) {
    const size_t mlen = sizeof(CERNO_DELEGATE_ABI_MARKER) - 1;
    if (file_size < mlen || file_size > 16u * 1024u * 1024u) return 0;
    void *base = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) return 0;
    const unsigned char *p = (const unsigned char *)base;
    int found = 0;
    const unsigned char first = (unsigned char)CERNO_DELEGATE_ABI_MARKER[0];
    size_t limit = file_size - mlen;
    for (size_t i = 0; i <= limit; ++i) {
        if (p[i] == first && memcmp(p + i, CERNO_DELEGATE_ABI_MARKER, mlen) == 0) {
            found = 1;
            break;
        }
    }
    munmap(base, file_size);
    return found;
}

static int cerno_open_trusted_dir_at(int parent_fd, const char *name, uid_t uid, int nofollow) {
    if (!name || !name[0]) return -1;
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
    if (nofollow) flags |= O_NOFOLLOW;
    int fd = openat(parent_fd, name, flags);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != uid || (st.st_mode & 0022) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int cerno_get_trusted_home_dir(char *out, size_t cap) {
    if (!out || cap < 2) return 0;
    out[0] = '\0';
    if (cerno_is_privileged_proc()) return 0;
    struct passwd *pw = getpwuid(geteuid());
    if (!pw || !pw->pw_dir || pw->pw_dir[0] != '/') return 0;
    size_t len = strlen(pw->pw_dir);
    if (len == 0 || len >= cap) return 0;
    memcpy(out, pw->pw_dir, len + 1);
    return 1;
}

static int cerno_open_user_agent_conf_fd(void) {
    char home_dir[768];
    if (!cerno_get_trusted_home_dir(home_dir, sizeof(home_dir))) return -1;
    uid_t uid = geteuid();
    int home_fd = cerno_open_trusted_dir_at(AT_FDCWD, home_dir, uid, 0);
    if (home_fd < 0) return -1;
    int cfg_fd = cerno_open_trusted_dir_at(home_fd, ".config", uid, 1);
    close(home_fd);
    if (cfg_fd < 0) return -1;
    int cerno_fd = cerno_open_trusted_dir_at(cfg_fd, "cerno", uid, 1);
    close(cfg_fd);
    if (cerno_fd < 0) return -1;
    int fd = openat(cerno_fd, "agent-procs.conf", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    close(cerno_fd);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != uid || (st.st_mode & 0022) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static const char *cerno_resolve_delegated_model_path(void) {
    static char resolved[1024];
    const char *fallback = "/etc/cerno/cernibundus_ssm.int8.cerno";
    char home_dir[768];
    if (!cerno_get_trusted_home_dir(home_dir, sizeof(home_dir))) return fallback;

    uid_t uid = geteuid();
    int home_fd = cerno_open_trusted_dir_at(AT_FDCWD, home_dir, uid, 0);
    if (home_fd < 0) return fallback;
    int local_fd = cerno_open_trusted_dir_at(home_fd, ".local", uid, 1);
    close(home_fd);
    if (local_fd < 0) return fallback;
    int share_fd = cerno_open_trusted_dir_at(local_fd, "share", uid, 1);
    close(local_fd);
    if (share_fd < 0) return fallback;
    int cerno_fd = cerno_open_trusted_dir_at(share_fd, "cerno", uid, 1);
    close(share_fd);
    if (cerno_fd < 0) return fallback;
    int models_fd = cerno_open_trusted_dir_at(cerno_fd, "models", uid, 1);
    close(cerno_fd);
    if (models_fd < 0) return fallback;

    int mfd = openat(models_fd, "cernibundus_ssm.int8.cerno", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (mfd < 0) {
        close(models_fd);
        return fallback;
    }
    struct stat st_m;
    unsigned char magic[4] = {0, 0, 0, 0};
    ssize_t mr = -1;
    do {
        mr = read(mfd, magic, 4);
    } while (mr < 0 && errno == EINTR);
    int model_ok = (fstat(mfd, &st_m) == 0 && S_ISREG(st_m.st_mode) &&
                    st_m.st_uid == uid && (st_m.st_mode & 0022) == 0 &&
                    st_m.st_size >= 32 && mr == 4 &&
                    memcmp(magic, "CERN", 4) == 0);
    close(mfd);
    if (!model_ok) {
        close(models_fd);
        return fallback;
    }

    struct stat st_cut;
    if (fstatat(models_fd, "cernibundus_ssm.int8.cerno.cutoffs", &st_cut, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(st_cut.st_mode) || st_cut.st_uid != uid || (st_cut.st_mode & 0022) != 0) {
            close(models_fd);
            return fallback;
        }
    } else if (errno != ENOENT) {
        close(models_fd);
        return fallback;
    }
    close(models_fd);

    int nw = snprintf(resolved, sizeof(resolved), "%s/.local/share/cerno/models/cernibundus_ssm.int8.cerno", home_dir);
    if (nw <= 0 || (size_t)nw >= sizeof(resolved)) return fallback;
    return resolved;
}

static void cerno_try_exec_user_delegate(int argc, char **argv) {
    if (argc <= 0 || !argv || !argv[0]) return;
    if (cerno_is_privileged_proc() || cerno_proc_has_linux_caps()) return;
    if (cerno_exe_is_system_bash() != 1) return;

    char home_dir[768];
    if (!cerno_get_trusted_home_dir(home_dir, sizeof(home_dir))) return;

    uid_t uid = geteuid();
    int home_fd = cerno_open_trusted_dir_at(AT_FDCWD, home_dir, uid, 0);
    if (home_fd < 0) return;
    int local_fd = cerno_open_trusted_dir_at(home_fd, ".local", uid, 1);
    close(home_fd);
    if (local_fd < 0) return;
    int bin_fd = cerno_open_trusted_dir_at(local_fd, "bin", uid, 1);
    close(local_fd);
    if (bin_fd < 0) return;

    struct stat st_lnk;
    char lnk_target[32];
    if (fstatat(bin_fd, "cerno-bash-delegate", &st_lnk, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISLNK(st_lnk.st_mode) || st_lnk.st_uid != uid) {
        close(bin_fd);
        return;
    }
    ssize_t lnk_n = readlinkat(bin_fd, "cerno-bash-delegate", lnk_target, sizeof(lnk_target) - 1);
    if (lnk_n != 5 || memcmp(lnk_target, "cerno", 5) != 0) {
        close(bin_fd);
        return;
    }

    int exe_fd = openat(bin_fd, "cerno", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    close(bin_fd);
    if (exe_fd < 0) return;

    struct stat st_exe, st_self;
    if (fstat(exe_fd, &st_exe) != 0 || !S_ISREG(st_exe.st_mode) ||
        st_exe.st_uid != uid || (st_exe.st_mode & 0022) != 0 || (st_exe.st_mode & 0100) == 0) {
        close(exe_fd);
        return;
    }
    if (stat("/proc/self/exe", &st_self) != 0 ||
        (st_self.st_dev == st_exe.st_dev && st_self.st_ino == st_exe.st_ino)) {
        close(exe_fd);
        return;
    }
    /* Verify target binary itself supports `cerno-bash-delegate` ABI (guards stale symlink + downgraded binary). */
    if (!cerno_fd_has_delegate_abi_marker(exe_fd, (size_t)st_exe.st_size)) {
        close(exe_fd);
        return;
    }

    char **new_argv = (char **)malloc((size_t)(argc + 2) * sizeof(char *));
    if (!new_argv) {
        close(exe_fd);
        return;
    }
    new_argv[0] = (char *)"cerno-bash-delegate";
    for (int i = 0; i < argc; ++i) new_argv[i + 1] = argv[i];
    new_argv[argc + 1] = NULL;

    /* Replace current image with verified user binary; falls back to built-in on error. */
    fexecve(exe_fd, new_argv, environ);
    free(new_argv);
    close(exe_fd);
}

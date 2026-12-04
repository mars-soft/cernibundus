/* Socket state queries and kernel timed-wait / activity inspection for `cerno_exec`. */

static int inode_in_list(uint64_t ino, const uint64_t *arr, int n) {
    for (int i = 0; i < n; ++i) {
        if (arr[i] == ino) return 1;
    }
    return 0;
}

static void collect_single_pid_socket_inodes(
    pid_t p,
    uint64_t *inodes,
    int *n_inodes,
    int max_inodes,
    const uint64_t *exclude,
    int n_exclude
) {
    if (*n_inodes >= max_inodes) return;
    char fd_dir[64];
    if (p <= 0) snprintf(fd_dir, sizeof(fd_dir), "/proc/self/fd");
    else snprintf(fd_dir, sizeof(fd_dir), "/proc/%d/fd", (int)p);
    DIR *d = opendir(fd_dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && *n_inodes < max_inodes) {
        if (de->d_name[0] == '.') continue;
        char lpath[320], target[128];
        if (p <= 0) snprintf(lpath, sizeof(lpath), "/proc/self/fd/%s", de->d_name);
        else snprintf(lpath, sizeof(lpath), "/proc/%d/fd/%s", (int)p, de->d_name);
        ssize_t ln = readlink(lpath, target, sizeof(target) - 1);
        if (ln > 8) {
            target[ln] = '\0';
            if (strncmp(target, "socket:[", 8) == 0) {
                uint64_t ino = (uint64_t)strtoull(target + 8, NULL, 10);
                if (ino > 0 && !inode_in_list(ino, exclude, n_exclude) && !inode_in_list(ino, inodes, *n_inodes)) {
                    inodes[(*n_inodes)++] = ino;
                }
            }
        }
    }
    closedir(d);
}

static int pid_in_list(pid_t p, const pid_t *arr, int n) {
    for (int i = 0; i < n; ++i) {
        if (arr[i] == p) return 1;
    }
    return 0;
}

static void collect_pid_tree_pids(pid_t p, int depth, pid_t *out, int *n_out, int max_out) {
    if (p <= 0 || depth > 8 || *n_out >= max_out) return;
    if (!pid_in_list(p, out, *n_out)) out[(*n_out)++] = p;
    pid_t kids[256];
    int n_kids = list_pid_children_all_threads(p, kids, 256);
    for (int i = 0; i < n_kids && *n_out < max_out; ++i) {
        collect_pid_tree_pids(kids[i], depth + 1, out, n_out, max_out);
    }
}

static int proc_net_inet_has_state_inode(
    const char *proc_path,
    unsigned int want_state,
    const uint64_t *inodes,
    int n_inodes
) {
    FILE *fp = fopen(proc_path, "r");
    if (!fp) return -1;
    char line[512];
    int found = 0;
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; }
    while (fgets(line, sizeof(line), fp)) {
        unsigned int st = 0;
        unsigned long long ino = 0;
        if (sscanf(line, " %*d: %*64[0-9A-Fa-f]:%*x %*64[0-9A-Fa-f]:%*x %x %*x:%*x %*x:%*x %*x %*u %*d %llu", &st, &ino) == 2) {
            if (st == want_state && ino > 0 && inode_in_list((uint64_t)ino, inodes, n_inodes)) {
                found = 1;
                break;
            }
        }
    }
    fclose(fp);
    return found;
}

static int proc_net_unix_has_connected_inode(const uint64_t *inodes, int n_inodes) {
    FILE *fp = fopen("/proc/net/unix", "r");
    if (!fp) return -1;
    char line[512];
    int found = 0;
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; }
    while (fgets(line, sizeof(line), fp)) {
        unsigned int stype = 0, st = 0;
        unsigned long long ino = 0;
        if (sscanf(line, " %*x: %*x %*x %*x %x %x %llu", &stype, &st, &ino) == 3) {
            if ((stype == 1u || stype == 5u) && (st == 2u || st == 3u || st == 4u) && ino > 0 &&
                inode_in_list((uint64_t)ino, inodes, n_inodes)) {
                found = 1;
                break;
            }
        }
    }
    fclose(fp);
    return found;
}

static int proc_net_inet_scan_both(
    const char *proc_path,
    int check_connected,
    const uint64_t *inodes,
    int n_inodes,
    int *has_listen,
    int *has_remote
) {
    FILE *fp = fopen(proc_path, "r");
    if (!fp) return -1;
    char line[512];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return 0; }
    while (fgets(line, sizeof(line), fp)) {
        unsigned int st = 0;
        unsigned long long ino = 0;
        if (sscanf(line, " %*d: %*64[0-9A-Fa-f]:%*x %*64[0-9A-Fa-f]:%*x %x %*x:%*x %*x:%*x %*x %*u %*d %llu", &st, &ino) == 2) {
            if (ino > 0 && inode_in_list((uint64_t)ino, inodes, n_inodes)) {
                if (st == 0x0Au) {
                    *has_listen = 1;
                    break;
                }
                if (check_connected && (st == 0x01u || st == 0x02u || st == 0x08u)) {
                    *has_remote = 1;
                }
            }
        }
    }
    fclose(fp);
    return 0;
}

static int query_pid_list_sockets(const pid_t *tree_pids, int n_tree, int check_connected, int *has_listen_out, int *has_remote_out) {
    int has_listen = 0, has_remote = 0;
    /* Invariant: cerno is single-threaded, invokes run_cerno_exec once per process,
     * and never creates new sockets after startup; keyed by getpid() across fork(). */
    static pid_t cached_self_pid = 0;
    static uint64_t cached_self_inodes[512];
    static int cached_n_self = 0;
    pid_t self_pid = getpid();
    if (cached_self_pid != self_pid) {
        cached_n_self = 0;
        collect_single_pid_socket_inodes(0, cached_self_inodes, &cached_n_self, 512, NULL, 0);
        cached_self_pid = self_pid;
    }
    uint64_t inodes[512];
    int n_inodes = 0;
    for (int i = 0; i < n_tree && n_inodes < 512; ++i) {
        collect_single_pid_socket_inodes(tree_pids[i], inodes, &n_inodes, 512, cached_self_inodes, cached_n_self);
    }
    int r4 = 0, r6 = 0, ru = 0;
    if (n_inodes > 0) {
        r4 = proc_net_inet_scan_both("/proc/net/tcp", check_connected, inodes, n_inodes, &has_listen, &has_remote);
        if (!has_listen) {
            r6 = proc_net_inet_scan_both("/proc/net/tcp6", check_connected, inodes, n_inodes, &has_listen, &has_remote);
        }
        if (check_connected && !has_listen && !has_remote) {
            if (proc_net_inet_has_state_inode("/proc/net/udp", 0x01u, inodes, n_inodes) == 1 ||
                proc_net_inet_has_state_inode("/proc/net/udp6", 0x01u, inodes, n_inodes) == 1) {
                has_remote = 1;
            } else {
                ru = proc_net_unix_has_connected_inode(inodes, n_inodes);
                if (ru == 1) has_remote = 1;
            }
        }
    }
    if (has_listen_out) *has_listen_out = has_listen;
    if (has_remote_out) *has_remote_out = has_remote;
    if (n_inodes > 0 && !has_listen && !has_remote) {
        if (check_connected) return (r4 < 0 && r6 < 0 && ru < 0) ? -1 : 0;
        return (r4 < 0 && r6 < 0) ? -1 : 0;
    }
    return 0;
}

static void cerno_ensure_tree_pids(pid_t root_pid, pid_t *tree_pids, int *n_tree, int *have_tree) {
    if (*have_tree) return;
    *n_tree = 0;
    collect_pid_tree_pids(root_pid, 0, tree_pids, n_tree, 512);
    *have_tree = 1;
}

static int cerno_pid_list_has_listen(const pid_t *tree_pids, int n_tree) {
    int has_listen = 0;
    int rc = query_pid_list_sockets(tree_pids, n_tree, 0, &has_listen, NULL);
    return has_listen ? 1 : rc;
}

static int has_pid_list_external_file_lock_wait(const pid_t *tree_pids, int n_tree) {
    if (n_tree <= 0) return 0;
    FILE *fp = fopen("/proc/locks", "r");
    if (!fp) return -1;
    char line[512];
    int found = 0;
    unsigned long cur_lock_id = 0;
    int have_cur = 0;
    int cur_holder_external = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long lid = 0;
        char tok1[32], tok2[32], tok3[32];
        long lpid = 0;
        if (sscanf(line, " %lu: %31s %31s %31s %ld", &lid, tok1, tok2, tok3, &lpid) == 5 &&
            strcmp(tok1, "->") != 0) {
            cur_lock_id = lid;
            have_cur = 1;
            cur_holder_external = (lpid > 0 && !pid_in_list((pid_t)lpid, tree_pids, n_tree));
        } else if (sscanf(line, " %lu: -> %31s %31s %31s %ld", &lid, tok1, tok2, tok3, &lpid) == 5) {
            if (have_cur && lid == cur_lock_id && cur_holder_external &&
                lpid > 0 && pid_in_list((pid_t)lpid, tree_pids, n_tree)) {
                found = 1;
                break;
            }
        }
    }
    fclose(fp);
    return found;
}

static int is_syscall_timed_wait(const char *sc_buf) {
    long nr = -1;
    unsigned long long a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0;
    int nf = sscanf(sc_buf, "%ld %llx %llx %llx %llx %llx %llx", &nr, &a0, &a1, &a2, &a3, &a4, &a5);
    if (nf < 1) return 0;
    /* Linux x86_64 timed-wait syscalls (sleep, restart_syscall, poll/epoll/select, futex, rt_sigtimedwait). */
    if (nr == 35 || nr == 230 || nr == 219) return 1; /* nanosleep, clock_nanosleep, restart_syscall */
    if (nr == 7) return (nf >= 4 && a2 != ~0ULL && a2 != 0xffffffffULL); /* poll(fds, nfds, timeout_ms) */
    if (nr == 232 || nr == 281) return (nf >= 5 && a3 != ~0ULL && a3 != 0xffffffffULL); /* epoll_wait/pwait */
    if (nr == 271) return (nf >= 4 && a2 != 0ULL); /* ppoll(..., tmo_p, ...) */
    if (nr == 23 || nr == 270) return (nf >= 6 && a4 != 0ULL); /* select / pselect6(..., timeout, ...) */
    if (nr == 441) return (nf >= 5 && a3 != 0ULL); /* epoll_pwait2(..., timeout, ...) */
    if (nr == 128) return (nf >= 4 && a2 != 0ULL); /* rt_sigtimedwait(..., uts, ...) */
    if (nr == 202) { /* futex(uaddr, op, val, timeout, ...) */
        unsigned int cmd = (unsigned int)(a1 & 0x7fu);
        int is_wait = (cmd == 0u || cmd == 6u || cmd == 9u || cmd == 11u || cmd == 13u);
        return (nf >= 5 && is_wait && a3 != 0ULL);
    }
    if (nr == 449) return (nf >= 5 && a3 != 0ULL); /* futex_waitv(..., timeout, ...) */
    return 0;
}

static int has_pid_active_timers(pid_t p) {
    char tpath[64];
    snprintf(tpath, sizeof(tpath), "/proc/%d/timers", (int)p);
    int tfd = open(tpath, O_RDONLY);
    if (tfd >= 0) {
        char tb[32];
        ssize_t tn = read(tfd, tb, sizeof(tb));
        close(tfd);
        if (tn > 0) return 1;
    }
    char fddir[64];
    snprintf(fddir, sizeof(fddir), "/proc/%d/fd", (int)p);
    DIR *d = opendir(fddir);
    if (!d) return 0;
    int armed = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char lp[320], tgt[128];
        snprintf(lp, sizeof(lp), "/proc/%d/fd/%s", (int)p, de->d_name);
        ssize_t ln = readlink(lp, tgt, sizeof(tgt) - 1);
        if (ln > 0) {
            tgt[ln] = '\0';
            if (strcmp(tgt, "anon_inode:[timerfd]") == 0) {
                char ip[320];
                snprintf(ip, sizeof(ip), "/proc/%d/fdinfo/%s", (int)p, de->d_name);
                FILE *fp = fopen(ip, "r");
                if (fp) {
                    char line[256];
                    while (fgets(line, sizeof(line), fp)) {
                        unsigned long long sec = 0, nsec = 0;
                        if (sscanf(line, "it_value: (%llu, %llu)", &sec, &nsec) == 2 && (sec > 0 || nsec > 0)) {
                            armed = 1;
                            break;
                        }
                    }
                    fclose(fp);
                }
                if (armed) break;
            }
        }
    }
    closedir(d);
    return armed;
}

static int has_pid_list_timed_wait(const pid_t *tree_pids, int n_tree) {
    for (int i = 0; i < n_tree; ++i) {
        pid_t p = tree_pids[i];
        char tdir_path[64];
        snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", (int)p);
        DIR *td = opendir(tdir_path);
        if (td) {
            struct dirent *de;
            while ((de = readdir(td)) != NULL) {
                if (de->d_name[0] == '.') continue;
                char sc_path[320];
                snprintf(sc_path, sizeof(sc_path), "/proc/%d/task/%s/syscall", (int)p, de->d_name);
                int scfd = open(sc_path, O_RDONLY);
                if (scfd >= 0) {
                    char scb[160];
                    ssize_t scn = read(scfd, scb, sizeof(scb) - 1);
                    close(scfd);
                    if (scn > 0) {
                        scb[scn] = '\0';
                        if (is_syscall_timed_wait(scb)) {
                            closedir(td);
                            return 1;
                        }
                    }
                }
                char tw_path[320];
                snprintf(tw_path, sizeof(tw_path), "/proc/%d/task/%s/wchan", (int)p, de->d_name);
                int wfd = open(tw_path, O_RDONLY);
                if (wfd >= 0) {
                    char wbuf[64];
                    ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
                    close(wfd);
                    if (wn > 0) {
                        wbuf[wn] = '\0';
                        if (strstr(wbuf, "nanosleep") != NULL) {
                            closedir(td);
                            return 1;
                        }
                    }
                }
            }
            closedir(td);
        }
        if (has_pid_active_timers(p)) return 1;
    }
    return 0;
}

static void inspect_pid_list_activity(
    const pid_t *tree_pids,
    int n_tree,
    uint64_t prev_cpu_ticks,
    uint64_t *cpu_ticks_out,
    int *has_run_or_disk_out,
    char *wchan_out,
    size_t wchan_cap
) {
    for (int i = 0; i < n_tree; ++i) {
        pid_t p = tree_pids[i];
        char st_path[64];
        snprintf(st_path, sizeof(st_path), "/proc/%d/stat", (int)p);
        int sfd = open(st_path, O_RDONLY);
        if (sfd >= 0) {
            char sbuf[512];
            ssize_t sn = read(sfd, sbuf, sizeof(sbuf) - 1);
            close(sfd);
            if (sn > 0) {
                sbuf[sn] = '\0';
                char *rp = strrchr(sbuf, ')');
                if (rp && rp[1] == ' ' && rp[2] != '\0') {
                    if (rp[2] == 'R' || rp[2] == 'D') *has_run_or_disk_out = 1;
                    unsigned long long ut = 0, st = 0;
                    long long cut = 0, cst = 0;
                    int nf = sscanf(rp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu %lld %lld", &ut, &st, &cut, &cst);
                    if (nf >= 2) {
                        uint64_t ticks = (uint64_t)(ut + st);
                        if (nf >= 4) {
                            if (cut > 0) ticks += (uint64_t)cut;
                            if (cst > 0) ticks += (uint64_t)cst;
                        }
                        *cpu_ticks_out += ticks;
                    }
                }
            }
        }
    }
    /* When process-group CPU ticks already advanced, the tree is actively running;
     * skip scanning per-thread /proc/<pid>/task/<tid>/{stat,wchan} across worker pools. */
    if (*cpu_ticks_out > prev_cpu_ticks) return;
    int wchan_has_futex = (wchan_cap == 0 || (wchan_out[0] != '\0' && strstr(wchan_out, "futex") != NULL));
    for (int i = 0; i < n_tree && (!*has_run_or_disk_out || !wchan_has_futex); ++i) {
        pid_t p = tree_pids[i];
        char tdir_path[64];
        snprintf(tdir_path, sizeof(tdir_path), "/proc/%d/task", (int)p);
        DIR *td = opendir(tdir_path);
        if (!td) continue;
        struct dirent *de;
        while ((de = readdir(td)) != NULL && (!*has_run_or_disk_out || !wchan_has_futex)) {
            if (de->d_name[0] == '.') continue;
            if (!*has_run_or_disk_out) {
                char ts_path[320];
                snprintf(ts_path, sizeof(ts_path), "/proc/%d/task/%s/stat", (int)p, de->d_name);
                int tfd = open(ts_path, O_RDONLY);
                if (tfd >= 0) {
                    char tbuf[256];
                    ssize_t tn = read(tfd, tbuf, sizeof(tbuf) - 1);
                    close(tfd);
                    if (tn > 0) {
                        tbuf[tn] = '\0';
                        char *trp = strrchr(tbuf, ')');
                        if (trp && trp[1] == ' ' && (trp[2] == 'R' || trp[2] == 'D')) *has_run_or_disk_out = 1;
                    }
                }
            }
            if (!wchan_has_futex) {
                char tw_path[320];
                snprintf(tw_path, sizeof(tw_path), "/proc/%d/task/%s/wchan", (int)p, de->d_name);
                int wfd = open(tw_path, O_RDONLY);
                if (wfd >= 0) {
                    char wbuf[64];
                    ssize_t wn = read(wfd, wbuf, sizeof(wbuf) - 1);
                    close(wfd);
                    if (wn > 0) {
                        wbuf[wn] = '\0';
                        while (wn > 0 && isspace((unsigned char)wbuf[wn - 1])) wbuf[--wn] = '\0';
                        int is_futex = (strstr(wbuf, "futex") != NULL);
                        if (wn > 0 && strcmp(wbuf, "0") != 0 && strcmp(wbuf, "do_wait") != 0 &&
                            (wchan_out[0] == '\0' || strcmp(wchan_out, "pipe_read") == 0 || is_futex)) {
                            snprintf(wchan_out, wchan_cap, "%s", wbuf);
                            if (is_futex) wchan_has_futex = 1;
                        }
                    }
                }
            }
        }
        closedir(td);
    }
}

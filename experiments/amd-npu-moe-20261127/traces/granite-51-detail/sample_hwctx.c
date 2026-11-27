// Poll AMD XDNA's read-only GET_INFO/HW_CONTEXTS ioctl as an ordinary user.
// Raw format (little endian x86_64): 8-byte magic NPUSCA01; repeated
// 32-byte sample header followed by nctx exact 64-byte UAPI context records.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

struct query { uint32_t param, buffer_size; uint64_t buffer; };
struct hwctx {
    uint32_t context_id, start_col, num_col, pad;
    int64_t pid;
    uint64_t submissions, completions, migrations, preemptions, errors;
};
struct sample {
    uint64_t begin_ns, end_ns;
    int32_t rc, error;
    uint32_t returned_size, nctx;
};
_Static_assert(sizeof(struct query) == 16, "GET_INFO ABI");
_Static_assert(sizeof(struct hwctx) == 64, "HW_CONTEXTS ABI");
_Static_assert(sizeof(struct sample) == 32, "sample format");
#define GET_INFO _IOWR('d', 0x47, struct query)
#define MAX_CTX 64
static volatile sig_atomic_t stop;
static void halt(int sig) { (void)sig; stop = 1; }
static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s output.bin [period_ns=10000] [max_seconds=45]\n", argv[0]); return 2; }
    uint64_t period = argc > 2 ? strtoull(argv[2], NULL, 10) : 10000;
    uint64_t max_ns = (argc > 3 ? strtoull(argv[3], NULL, 10) : 45) * 1000000000ULL;
    signal(SIGINT, halt); signal(SIGTERM, halt);
    const char *device = getenv("NPU_DEVICE");
    if (!device || !*device) device = "/dev/accel/accel0";
    int fd = open(device, O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open accel0"); return 1; }
    FILE *out = fopen(argv[1], "wb");
    if (!out) { perror("output"); close(fd); return 1; }
    setvbuf(out, NULL, _IOFBF, 1 << 20);
    fwrite("NPUSCA01", 8, 1, out);
    struct hwctx ctx[MAX_CTX];
    const char *target_env = getenv("TARGET_PID");
    int64_t target_pid = target_env ? strtoll(target_env, NULL, 10) : -1;
    uint64_t start = now(), next = start, samples = 0, failures = 0;
    fprintf(stderr, "READY pid=%d start_ns=%" PRIu64 " ioctl=0x%lx param=5 period_ns=%" PRIu64 "\n", getpid(), start, (unsigned long)GET_INFO, period);
    fflush(stderr);
    while (!stop && now() - start < max_ns) {
        // Zeroing permits validation across kernel revisions whose returned
        // buffer_size represents bytes written or bytes remaining.
        memset(ctx, 0, sizeof(ctx));
        struct query q = {5, sizeof(ctx), (uintptr_t)ctx};
        struct sample s = {0};
        s.begin_ns = now();
        s.rc = ioctl(fd, GET_INFO, &q);
        s.error = s.rc < 0 ? errno : 0;
        s.end_ns = now();
        s.returned_size = q.buffer_size;
        if (s.rc == 0) {
            while (s.nctx < MAX_CTX && ctx[s.nctx].pid > 0) s.nctx++;
        } else failures++;
        if (target_pid > 0) {
            unsigned kept = 0;
            for (unsigned j = 0; j < s.nctx; ++j) {
                if (ctx[j].pid == target_pid) ctx[kept++] = ctx[j];
            }
            s.nctx = kept;
        }
        if (fwrite(&s, sizeof(s), 1, out) != 1 ||
            (s.nctx && fwrite(ctx, sizeof(*ctx), s.nctx, out) != s.nctx)) {
            perror("write"); fclose(out); close(fd); return 1;
        }
        samples++;
        if (s.nctx == MAX_CTX) { fprintf(stderr, "Context buffer full; aborting to avoid truncation\n"); failures++; break; }
        if (period) {
            next += period;
            uint64_t current = now();
            if (current > next) next = current;
            while (!stop && now() < next) __asm__ volatile("pause");
        }
    }
    uint64_t end = now();
    int failed = fclose(out);
    close(fd);
    fprintf(stderr, "DONE samples=%" PRIu64 " failures=%" PRIu64 " elapsed_ns=%" PRIu64 "\n", samples, failures, end-start);
    return (failed || failures) ? 1 : 0;
}

#include "tt-ops.cuh"

#include <cstdlib>
#include <cstring>

bool ggml_cuda_tt_op_disabled(const char * id) {
    static const char * env = getenv("GGML_TT_DISABLE");

    if (env == NULL || env[0] == '\0') {
        return false;
    }
    if (strcmp(env, "all") == 0) {
        return true;
    }

    const size_t len = strlen(id);

    const char * p = env;
    while (*p != '\0') {
        const char * comma = strchr(p, ',');
        const size_t n = comma ? (size_t) (comma - p) : strlen(p);

        if (n == len && strncmp(p, id, len) == 0) {
            return true;
        }

        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }

    return false;
}

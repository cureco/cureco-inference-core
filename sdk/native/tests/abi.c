#include <cureco/inference.h>
#include <stdio.h>
int main(void) {
    ci_engine *engine = (ci_engine *)1;
    ci_result *result = (ci_result *)1;
    size_t count = 42;
    if (ci_abi_version() != 1) return 1;
    if (ci_create(NULL, "{}", &engine) == 0 || engine != NULL) return 2;
    if (!ci_last_error() || !*ci_last_error()) return 3;
    if (ci_run(NULL, NULL, 0, 0, 0, 0, 0, NULL, 0, .25f, &result) == 0 || result != NULL) return 4;
    if (ci_result_mask(NULL, &count) != NULL || count != 0) return 5;
    result = (ci_result *)1;
    if (ci_run_with_options(NULL, NULL, 0, 0, 0, 0, 0, NULL, 0, "{}", &result) == 0 || result != NULL) return 6;
    count = 42;
    if (ci_result_confidence(NULL, &count) != NULL || count != 0) return 7;
    {
        int32_t w = 7, h = 7;
        if (ci_result_activation_map(NULL, &w, &h) != NULL || w != 0 || h != 0) return 8;
    }
    result = (ci_result *)1;
    if (ci_run_batch(NULL, NULL, 0, 0, 0, 0, 0, 1, 0, NULL, 0, NULL, &result) == 0 || result != NULL) return 9;
    count = 42;
    if (ci_result_tensor(NULL, &count) != NULL || count != 0) return 10;
    ci_result_destroy(NULL); ci_destroy(NULL);
    puts("PASS: ABI version, null arguments, error and ownership contracts");
    return 0;
}

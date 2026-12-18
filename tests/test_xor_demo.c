#include "ai/xor_demo.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int tests_passed = 0;

static void check(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static int same_result(const SneXorResult *left, const SneXorResult *right)
{
    size_t i = 0U;

    if (left->initial_loss != right->initial_loss ||
        left->final_loss != right->final_loss ||
        left->correct != right->correct ||
        left->epochs_run != right->epochs_run) {
        return 0;
    }

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        if (left->outputs[i] != right->outputs[i]) {
            return 0;
        }
    }

    return 1;
}

static void test_defaults(void)
{
    SneXorConfig config;

    config.hidden_size = 0U;
    config.epochs = 0U;
    config.learning_rate = 0.0;
    config.seed = 0U;

    sne_xor_default_config(&config);

    check(config.hidden_size == SNE_XOR_DEFAULT_HIDDEN && config.hidden_size == 4U,
          "defaults: the hidden width is four");
    check(config.epochs == SNE_XOR_DEFAULT_EPOCHS && config.epochs == 20000U,
          "defaults: the epoch count is twenty thousand");
    check(config.learning_rate == SNE_XOR_DEFAULT_LR && config.learning_rate == 0.5,
          "defaults: the learning rate is one half");
    check(config.seed == SNE_XOR_DEFAULT_SEED && config.seed == 1U,
          "defaults: the seed is one");

    sne_xor_default_config(NULL);
    check(config.hidden_size == 4U && config.epochs == 20000U,
          "defaults: a NULL config is ignored");
}

static void test_validate(void)
{
    SneXorConfig config;

    sne_xor_default_config(&config);

    check(sne_xor_validate_config(NULL) == SNE_ERR_NULL_PTR,
          "validate: rejects a NULL config");
    check(sne_xor_validate_config(&config) == SNE_OK,
          "validate: accepts the defaults");

    config.hidden_size = 0U;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a zero hidden width");
    config.hidden_size = SNE_XOR_MAX_HIDDEN + 1U;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a hidden width above the maximum");
    config.hidden_size = SNE_XOR_MAX_HIDDEN;
    check(sne_xor_validate_config(&config) == SNE_OK,
          "validate: accepts the maximum hidden width");

    config.hidden_size = SNE_XOR_DEFAULT_HIDDEN;
    config.epochs = 0U;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a zero epoch count");
    config.epochs = SNE_XOR_MAX_EPOCHS + 1U;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects an epoch count above the maximum");
    config.epochs = SNE_XOR_MAX_EPOCHS;
    check(sne_xor_validate_config(&config) == SNE_OK,
          "validate: accepts the maximum epoch count");

    config.epochs = SNE_XOR_DEFAULT_EPOCHS;
    config.learning_rate = 0.0;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a zero learning rate");
    config.learning_rate = -0.5;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a negative learning rate");
    config.learning_rate = (sne_real)NAN;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects a NaN learning rate");
    config.learning_rate = (sne_real)INFINITY;
    check(sne_xor_validate_config(&config) == SNE_ERR_INVALID_ARG,
          "validate: rejects an infinite learning rate");
    config.learning_rate = SNE_XOR_DEFAULT_LR;
    check(sne_xor_validate_config(&config) == SNE_OK,
          "validate: accepts the defaults again");
}

static void test_tables(void)
{
    const sne_real *inputs = sne_xor_inputs();
    const sne_real *targets = sne_xor_targets();

    check(inputs != NULL && targets != NULL,
          "tables: both tables are exposed");
    check(inputs[0] == 0.0 && inputs[1] == 0.0 &&
          inputs[2] == 0.0 && inputs[3] == 1.0 &&
          inputs[4] == 1.0 && inputs[5] == 0.0 &&
          inputs[6] == 1.0 && inputs[7] == 1.0,
          "tables: the inputs are the four corners in order");
    check(targets[0] == 0.0 && targets[1] == 1.0 &&
          targets[2] == 1.0 && targets[3] == 0.0,
          "tables: the targets are the XOR truth table");
    check(sne_xor_inputs() == inputs && sne_xor_targets() == targets,
          "tables: the pointers are stable across calls");
}

static void test_classify(void)
{
    check(sne_xor_classify(0.5) == 1, "classify: one half is a one");
    check(sne_xor_classify(0.500001) == 1, "classify: just above one half is a one");
    check(sne_xor_classify(0.499999) == 0, "classify: just below one half is a zero");
    check(sne_xor_classify(0.0) == 0, "classify: zero is a zero");
    check(sne_xor_classify(1.0) == 1, "classify: one is a one");
}

static void test_build(void)
{
    SneXorConfig config;
    Network net;

    sne_xor_default_config(&config);

    check(sne_xor_build_network(NULL, &net) == SNE_ERR_NULL_PTR,
          "build: rejects a NULL config");
    check(sne_xor_build_network(&config, NULL) == SNE_ERR_NULL_PTR,
          "build: rejects a NULL out_network");

    config.hidden_size = 0U;
    check(sne_xor_build_network(&config, &net) == SNE_ERR_INVALID_ARG,
          "build: rejects an invalid config before allocating");

    sne_xor_default_config(&config);
    check(sne_xor_build_network(&config, &net) == SNE_OK,
          "build: the default network is created");
    check(net.num_layers == 2U, "build: the network has two layers");
    check(net.layers[0].input_size == 2U && net.layers[0].output_size == 4U,
          "build: layer 0 is 2 -> 4");
    check(net.layers[1].input_size == 4U && net.layers[1].output_size == 1U,
          "build: layer 1 is 4 -> 1");
    check(net.layers[0].act_type == ACT_SIGMOID &&
          net.layers[1].act_type == ACT_SIGMOID,
          "build: both layers use sigmoid");
    check(sne_network_param_count(&net) == 17U,
          "build: the network owns seventeen parameters");
    check(sne_network_validate(&net) == SNE_OK,
          "build: the network validates");

    sne_network_destroy(&net);
}

static void test_evaluate(void)
{
    SneXorConfig config;
    SneXorResult result;
    Network net;
    Network zeroed;
    size_t i = 0U;
    int inside = 1;

    sne_xor_default_config(&config);

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(sne_xor_evaluate(NULL, &result) == SNE_ERR_NULL_PTR,
          "evaluate: rejects a NULL network");
    check(sne_xor_evaluate(&zeroed, NULL) == SNE_ERR_NULL_PTR,
          "evaluate: rejects a NULL result");
    check(sne_xor_evaluate(&zeroed, &result) == SNE_ERR_INVALID_ARG,
          "evaluate: rejects a zeroed network");

    check(sne_xor_build_network(&config, &net) == SNE_OK &&
          sne_xor_evaluate(&net, &result) == SNE_OK,
          "evaluate: a freshly built network is evaluated");

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        if (!(result.outputs[i] > 0.0 && result.outputs[i] < 1.0)) {
            inside = 0;
        }
    }

    check(inside, "evaluate: every output is a strict probability");
    check(result.correct <= SNE_XOR_SAMPLE_COUNT,
          "evaluate: the correct count stays inside the sample count");
    check(isfinite(result.final_loss) && result.final_loss >= 0.0,
          "evaluate: the final loss is finite and non-negative");

    sne_network_destroy(&net);
}

static void test_train(void)
{
    SneXorConfig config;
    SneXorResult result;
    Network net;

    sne_xor_default_config(&config);

    net.num_layers = 0U;
    net.layers = NULL;

    check(sne_xor_train(NULL, &net, &result) == SNE_ERR_NULL_PTR,
          "train: rejects a NULL config");
    check(sne_xor_train(&config, NULL, &result) == SNE_ERR_NULL_PTR,
          "train: rejects a NULL network");
    check(sne_xor_train(&config, &net, NULL) == SNE_ERR_NULL_PTR,
          "train: rejects a NULL result");
    check(sne_xor_train(&config, &net, &result) == SNE_ERR_INVALID_ARG,
          "train: rejects a zeroed network");

    check(sne_xor_build_network(&config, &net) == SNE_OK &&
          sne_xor_train(&config, &net, &result) == SNE_OK,
          "train: the default run completes");
    check(result.epochs_run == config.epochs,
          "train: every epoch was run");
    check(isfinite(result.initial_loss) && result.initial_loss > 0.0,
          "train: the initial loss is a finite positive number");
    check(fabs(result.initial_loss - 0.27798658388102937) < 1e-9,
          "train: seed one starts from the documented loss");
    check(result.final_loss < result.initial_loss,
          "train: the final loss is below the initial loss");
    check(result.final_loss < 1e-3,
          "train: the final loss is below one thousandth");
    check(result.correct == SNE_XOR_SAMPLE_COUNT,
          "train: all four samples are classified correctly");
    check(result.outputs[0] < 0.5 && result.outputs[1] >= 0.5 &&
          result.outputs[2] >= 0.5 && result.outputs[3] < 0.5,
          "train: the outputs follow the XOR truth table");

    sne_network_destroy(&net);
}

static void test_reproducible(void)
{
    SneXorConfig config;
    SneXorResult first;
    SneXorResult second;
    SneXorResult other;

    sne_xor_default_config(&config);

    check(sne_xor_run(&config, &first) == SNE_OK &&
          sne_xor_run(&config, &second) == SNE_OK,
          "reproducible: two runs with the same seed complete");
    check(same_result(&first, &second),
          "reproducible: the same seed reproduces every field bit for bit");

    config.seed = 2U;
    check(sne_xor_run(&config, &other) == SNE_OK,
          "reproducible: a second seed completes");
    check(other.initial_loss != first.initial_loss,
          "reproducible: a different seed starts from a different loss");
    check(other.correct == SNE_XOR_SAMPLE_COUNT,
          "reproducible: the second seed also learns all four samples");

    config.seed = 0U;
    check(sne_xor_run(&config, &other) == SNE_OK &&
          other.epochs_run == config.epochs &&
          isfinite(other.final_loss),
          "reproducible: seed zero is remapped and still runs");
}

static void test_run(void)
{
    SneXorConfig config;
    SneXorResult result;

    sne_xor_default_config(&config);

    check(sne_xor_run(NULL, &result) == SNE_ERR_NULL_PTR,
          "run: rejects a NULL config");
    check(sne_xor_run(&config, NULL) == SNE_ERR_NULL_PTR,
          "run: rejects a NULL result");

    config.epochs = 1U;
    check(sne_xor_run(&config, &result) == SNE_OK,
          "run: a single epoch run completes");
    check(result.epochs_run == 1U, "run: the epoch count is reported");
    check(isfinite(result.final_loss) && result.final_loss >= 0.0,
          "run: the single epoch loss is finite");

    config.hidden_size = 8U;
    config.epochs = SNE_XOR_DEFAULT_EPOCHS;
    check(sne_xor_run(&config, &result) == SNE_OK &&
          result.final_loss < result.initial_loss,
          "run: a wider hidden layer also reduces the loss");
}

static void test_demo(void)
{
    check(sne_xor_demo_main() == 0,
          "demo: the report exits zero when all four samples pass");
}

int main(void)
{
    printf("=== Running XOR Demo Unit Tests ===\n");
    test_defaults();
    test_validate();
    test_tables();
    test_classify();
    test_build();
    test_evaluate();
    test_train();
    test_reproducible();
    test_run();
    test_demo();
    printf("=== All XOR Demo Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}

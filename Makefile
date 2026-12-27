CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -Wpedantic -g
INCLUDES = -Iinclude
LIBS = -lm

# GNU make predefines RM as "rm -f". That is the POSIX spelling and the one the
# clean recipe wants, but mingw32-make on a host without the MSYS tools has no
# rm on PATH, and the recipe then fails before it deletes anything. The Windows
# branch spells the same deletion with the shell that is actually present.
# $(OS) is set to Windows_NT by the Windows environment itself, so the branch is
# chosen by the host and not by a flag the caller has to remember.
ifeq ($(OS),Windows_NT)
RM = cmd /C del /Q /F
else
RM = rm -f
endif

TARGET = saif_engine.exe

SRC = $(wildcard src/*.c src/core/*.c src/ai/*.c src/platform/*.c src/engineering/digital_logic/*.c)
HEADERS = $(wildcard include/*.h include/core/*.h include/ai/*.h include/platform/*.h include/engineering/*.h)

TEST_BINS = test_error.exe test_memory.exe test_math.exe test_digital_logic.exe test_truth_table.exe test_boolean_expression.exe test_boolean_equivalence.exe test_boolean_simplification.exe test_circuit.exe test_circuit_sim.exe test_circuit_verify.exe test_network.exe test_activation.exe test_forward.exe test_init.exe test_loss.exe test_backprop.exe test_serialize.exe test_xor_demo.exe test_model_roundtrip.exe test_model_adapter.exe test_backend_native.exe test_backend_onnx.exe
DEMO_BINS = circuit_demo.exe xor_demo.exe roundtrip_demo.exe
TRACK_BINS = test_boolean_simplification_track.exe

# Every .exe in the tree is a build artifact: .gitignore lists *.exe, so no
# binary here is tracked and none is a source of truth. Enumerating the names
# this file happens to know about left one behind on the 5da69ee run, because a
# binary built by an older Makefile or by hand is not in any of the lists. The
# glob is expanded when the recipe runs, so it sees the tree as it is then.
CLEAN_BINS = $(wildcard *.exe)

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(SRC) -o $(TARGET) $(LIBS)

test_error.exe: tests/test_error.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_error.c src/core/sne_error.c -o test_error.exe

test_memory.exe: tests/test_memory.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_memory.c src/core/sne_memory.c src/core/sne_error.c -o test_memory.exe

test_math.exe: tests/test_math.c src/core/math_ops.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_math.c src/core/math_ops.c -o test_math.exe $(LIBS)

test_digital_logic.exe: tests/test_digital_logic.c src/engineering/digital_logic/digital_logic.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_digital_logic.c src/engineering/digital_logic/digital_logic.c -o test_digital_logic.exe

test_truth_table.exe: tests/test_truth_table.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) tests/test_truth_table.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c -o test_truth_table.exe $(LIBS)

test_boolean_expression.exe: tests/test_boolean_expression.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c
	$(CC) $(CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

test_boolean_equivalence.exe: tests/test_boolean_equivalence.c src/engineering/digital_logic/boolean_equivalence.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_boolean_simplification.exe: tests/test_boolean_simplification.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_circuit.exe: tests/test_circuit.c src/engineering/digital_logic/circuit.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_circuit_sim.exe: tests/test_circuit_sim.c src/engineering/digital_logic/circuit_sim.c src/engineering/digital_logic/circuit.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_circuit_verify.exe: tests/test_circuit_verify.c src/engineering/digital_logic/circuit_verify.c src/engineering/digital_logic/circuit_sim.c src/engineering/digital_logic/circuit.c src/engineering/digital_logic/truth_table.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_network.exe: tests/test_network.c src/ai/network.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_activation.exe: tests/test_activation.c src/ai/activation.c src/core/math_ops.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_forward.exe: tests/test_forward.c src/ai/forward.c src/ai/activation.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_init.exe: tests/test_init.c src/ai/init.c src/ai/forward.c src/ai/activation.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_loss.exe: tests/test_loss.c src/ai/loss.c src/core/math_ops.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_backprop.exe: tests/test_backprop.c src/ai/backprop.c src/ai/loss.c src/ai/forward.c src/ai/activation.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_serialize.exe: tests/test_serialize.c src/ai/serialize.c src/ai/network.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_xor_demo.exe: tests/test_xor_demo.c src/ai/xor_demo.c src/ai/backprop.c src/ai/loss.c src/ai/forward.c src/ai/activation.c src/ai/init.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_model_roundtrip.exe: tests/test_model_roundtrip.c src/ai/model_roundtrip.c src/ai/xor_demo.c src/ai/serialize.c src/ai/backprop.c src/ai/loss.c src/ai/forward.c src/ai/activation.c src/ai/init.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_model_adapter.exe: tests/test_model_adapter.c src/ai/model_adapter.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_backend_native.exe: tests/test_backend_native.c src/ai/backend_native.c src/ai/model_adapter.c src/ai/serialize.c src/ai/forward.c src/ai/activation.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_backend_onnx.exe: tests/test_backend_onnx.c src/ai/backend_onnx.c src/platform/sne_dynlib.c src/ai/backend_native.c src/ai/model_adapter.c src/ai/serialize.c src/ai/forward.c src/ai/activation.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

circuit_demo.exe: src/demo/circuit_demo.c src/engineering/digital_logic/circuit_verify.c src/engineering/digital_logic/circuit_sim.c src/engineering/digital_logic/circuit.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) src/demo/circuit_demo.c src/engineering/digital_logic/circuit_verify.c src/engineering/digital_logic/circuit_sim.c src/engineering/digital_logic/circuit.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/core/sne_memory.c src/core/sne_error.c -o $@ $(LIBS)

xor_demo.exe: src/demo/xor_demo_main.c src/ai/xor_demo.c src/ai/backprop.c src/ai/loss.c src/ai/forward.c src/ai/activation.c src/ai/init.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

roundtrip_demo.exe: src/demo/roundtrip_main.c src/ai/model_roundtrip.c src/ai/xor_demo.c src/ai/serialize.c src/ai/backprop.c src/ai/loss.c src/ai/forward.c src/ai/activation.c src/ai/init.c src/ai/network.c src/core/math_ops.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $(filter %.c,$^) -o $@ $(LIBS)

test_boolean_simplification_track.exe: tests/test_boolean_simplification.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c $(HEADERS)
	$(CC) $(CFLAGS) -DSNE_MEMORY_TRACK $(INCLUDES) tests/test_boolean_simplification.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c -o $@ $(LIBS)

test: $(TEST_BINS)
	./test_error.exe
	./test_memory.exe
	./test_math.exe
	./test_digital_logic.exe
	./test_truth_table.exe
	./test_boolean_expression.exe
	./test_boolean_equivalence.exe
	./test_boolean_simplification.exe
	./test_circuit.exe
	./test_circuit_sim.exe
	./test_circuit_verify.exe
	./test_network.exe
	./test_activation.exe
	./test_forward.exe
	./test_init.exe
	./test_loss.exe
	./test_backprop.exe
	./test_serialize.exe
	./test_xor_demo.exe
	./test_model_roundtrip.exe
	./test_model_adapter.exe
	./test_backend_native.exe
	./test_backend_onnx.exe

demo: $(DEMO_BINS)
	./circuit_demo.exe
	./xor_demo.exe
	./roundtrip_demo.exe

test-track: $(TRACK_BINS)
	./test_boolean_simplification_track.exe

# del reports a missing file as an error, so the recipe passes only the names
# that exist at the moment it runs. An empty list prints one line and exits
# zero, which keeps clean idempotent on a tree that is already clean without a
# leading - that would hide a real failure behind a silent success.
clean:
	$(if $(CLEAN_BINS),$(RM) $(CLEAN_BINS),echo clean: no binary to remove)

.PHONY: all test test-track demo clean

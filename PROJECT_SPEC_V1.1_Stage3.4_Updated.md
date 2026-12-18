# SAIF Neural Engine (SNE)

## Unified Project Specification — Modular Engineering Intelligence Platform

- **Version:** 1.1 (Official Master Reference — Supersedes v1.0)

## Project Status

- Current Gate: Gate 6 — Pretrained Model Integration (Next)
- Current Stage: Gate 5 closed — Stages 5.1 through 5.7 completed and verified
- Latest Completed Stage: Stage 5.7 — Model Round Trip (Gate 5 exit review)
- Gate 3 Status: Completed
- Gate 4 Status: Completed
- Gate 5 Status: Completed
- Stage 3.4 Status: Completed and Verified
- Stage 3.5 Status: Completed and Verified
- Stage 3.6 Status: Completed and Verified
- Stage 4.1 Status: Completed and Verified
- Stage 4.2 Status: Completed and Verified
- Stage 4.3 Status: Completed and Verified
- Stage 5.1 Status: Completed and Verified
- Stage 5.2 Status: Completed and Verified
- Stage 5.3 Status: Completed and Verified
- Stage 5.4 Status: Completed and Verified
- Stage 5.5 Status: Completed and Verified
- Stage 5.6 Status: Completed and Verified
- Stage 5.7 Status: Completed and Verified
- Last Updated: December 18, 2026

## Stage 3.4 – 3.6 Verification

- Boolean Expression Unit Tests: 94/94 PASSED
- Boolean Equivalence Tests: 7 passed, 0 failed
- Boolean Simplification Tests: 289 passed, 0 failed
- Truth Table Unit Tests: 22/22 PASSED
- Error Handling Tests: 11/11 PASSED
- Memory Management Tests: 15/15 PASSED
- Engineering Math Tests: 25/25 PASSED
- Digital Logic Tests: 41/41 PASSED (logic gates, Half Adder, and Full Adder)
- Total across all eight test executables: 504 checks, 0 failures
- All listed test executables ran successfully in the reported verification
- Main Engine Build: PASSED
- Main Engine Runtime: PASSED (`SAIF Neural Engine initialized.`)
- GCC Compiler Warnings: None observed in the reported build output

**Stage 3.4 Scope:** Canonical SOP is generated from truth-table rows with output HIGH (1); canonical POS is generated from rows with output LOW (0). Expressions can be evaluated against input combinations.

**Stage 3.5 Scope:** Deterministic equivalence checking between two Boolean expressions by comparing evaluation results across every truth-table row, returning `SneStatus` and rejecting NULL pointers, invalid inputs, and mismatched variable counts.

**Stage 3.6 Scope:** Quine–McCluskey simplification producing prime implicants, followed by a Greedy prime-implicant cover. The result is verified equivalent to the original function across every row. See section 6.3 for the minimality limitation.

---

## Gate 4 Verification (December 17, 2026)

- Circuit Unit Tests: 65/65 PASSED
- Circuit Simulation Unit Tests: 117/117 PASSED
- Circuit Verification Unit Tests: 103/103 PASSED
- Total across all eleven test executables: 789 checks, 0 failures
- Main Engine Build: PASSED (`circuit_verify.c` linked into `saif_engine.exe`)
- GCC Compiler Warnings: None in the test builds, the engine build and the demo build
- Practical demo program: `src/demo/circuit_demo.c` (Half Adder: structure check, truth tables, canonical and simplified SOP)

Stage 4.1 Scope: Circuit graph as a DAG of typed nodes and directed edges, with create/destroy, add/remove node, add/remove edge and node lookup. A second edge driving an already driven input port and a self-loop are rejected at insertion time.

Stage 4.2 Scope: Combinational signal flow. The simulation computes a topological order when it is prepared, so a circuit that cannot be ordered is rejected before any value is produced. INPUT values are kept as driven, CONSTANT nodes take their value from the simulation state, and every other node is recomputed from its input ports.

Stage 4.3 Scope: Structural validation (cycles of any length, fan-in that does not match the node kind, undriven gate input ports), truth-table extraction for any live node, and comparison of a node against an expected truth table. A table whose shape differs from the input count is a caller error, not a mismatch.

---

## Gate 5 Verification (December 18, 2026)

- Model Round Trip Unit Tests: 59/59 PASSED
- Gate 5 exit review report: `parameters : 17`, `file size : 176 bytes`, `outputs : identical bit for bit`, `correct : 4 / 4 trained, 4 / 4 reloaded`, `corrupt file : rejected (status 5)`
- Main Engine Build: PASSED
- GCC Compiler Warnings: None in the test build and the demo build
- Practical demo program: `src/demo/roundtrip_main.c` (train, save to `models/xor.sne`, reload, compare, reject a damaged file)

Stage 5.1 Scope: Network core. Create and destroy a flat-layout Network, validate layer sizes and activation types, and expose a bounds-checked weight accessor. A failed allocation frees everything already allocated and leaves the output Network zeroed.

Stage 5.2 Scope: Activations and forward propagation. Sigmoid, ReLU and numerically stable Softmax with their derivatives, and a forward pass that writes `z` and `a` into the per-layer scratch buffers without allocating inside the loop.

Stage 5.3 Scope: He and Xavier initialization from a fixed seed through Box-Muller, with every bias set to zero, so a given seed reproduces the same network on every run.

Stage 5.4 Scope: Loss, output-gradient coupling, backpropagation and online SGD. The output delta stays specific to each (activation, loss) pair; the `y_hat - y` shortcut is used only for Sigmoid + BCE and Softmax + CE, never for MSE.

Stage 5.5 Scope: Binary `.sne` persistence. Little-endian integers, every parameter written as its 64 raw bits, and a reader that validates the magic, the version, the layer count, every layer size, every activation, the dimension chain, the total length, the FNV-1a checksum and the finiteness of every parameter before handing a Network back.

Stage 5.6 Scope: XOR training demo. A `2 -> 4 -> 1` sigmoid network trained on the four corners with a documented seed, learning rate and epoch count, reporting the initial loss, the final loss and the classification of all four samples.

Stage 5.7 Scope: Model round trip. The trained network is written to `models/xor.sne`, reloaded into a fresh Network and evaluated again, and the two evaluations are compared field by field with exact equality rather than a tolerance. A buffer or file with a single flipped bit is rejected, and the rejected load leaves the output Network zeroed.

---

## 1. Project Overview & Vision

### 1.1 Identity & Naming

**SAIF Neural Engine (SNE)** — **Modular Engineering Intelligence Platform**

بدأ المشروع في الإصدار `1.0` كمحرك شبكات عصبية تعليمي بلغة C، وتطوّر في الإصدار `1.1` ليصبح منصة ذكاء اصطناعي هندسية معيارية متعددة المحركات تجمع بين الخوارزميات الهندسية الحتمية الدقيقة، ومحرك تعلم آلي مبني من الصفر، ودعم مستقبلي للنماذج المدرّبة مسبقاً.

> **ملاحظة تسمية:** يُحافظ على الاسم `SAIF Neural Engine` والبادئة البرمجية `SNE` / `sne_` لضمان الاستمرارية مع بنية المشروع والملفات المنجزة.

### 1.2 Core Objectives

1. بناء نظام هندسي معياري (**Modular Architecture**) يفصل بين النواة والمحركات المتخصصة.
2. تطوير محركات هندسية مستقلة لكل تخصص، بدءاً بمجال **الدوائر الرقمية والمنطقية (Digital Logic & Digital Electronics)**.
3. استخدام الخوارزميات الرياضية والهندسية الدقيقة (**Deterministic Algorithms**) عند الحاجة إلى نتائج مؤكدة 100%.
4. بناء محرك تعلم آلي وشبكات عصبية (**MLP**) من الصفر بلغة C11 دون مكتبات AI جاهزة.
5. دعم دمج نماذج ذكاء اصطناعي مدرّبة مسبقاً (**Pretrained Models**) مستقبلاً عبر واجهات عزل مستقلة (**Adapters**).
6. تضمين طبقة تحقق هندسي (**Verification System**) لمنع الاعتماد الأعمى على مخرجات الذكاء الاصطناعي.
7. إتاحة التوسع مستقبلاً إلى مجالات الميكاترونكس والكهرباء والميكانيكا والتحكم والأنظمة المضمنة (**TinyML**).

### 1.3 Core Engineering Philosophy

> **Build the Core. Verify Every Gate. Scale with Purpose.**

رغم اتساع الرؤية طويلة المدى للمنصة، يلتزم التنفيذ بقاعدة صارمة ضد تضخم النطاق (**Anti-Scope-Creep**):

- لا يُبدأ ببناء عدة محركات في وقت واحد.
- أول منتج عملي قابل للاستخدام (**MVP 1**) هو **محرك الدوائر الرقمية والمنطقية (Gates 2–4)**.
- ثاني منتج عملي (**MVP 2**) هو **محرك الشبكات العصبية من الصفر واختبار XOR وحفظ `.sne` (Gate 5)**.
- لا يُنتقل إلى أي بوابة (**Gate**) قبل اجتياز معايير الخروج (**Exit Criteria**) للبوابة الحالية فعلياً.

---

## 2. Three-Pillar Technical Paradigm

لا تعتمد المنصة على الشبكات العصبية وحدها، بل تدمج ثلاث ركائز تقنية يختار بينها النظام حسب طبيعة المسألة:

1. **Deterministic Engineering Algorithms:**
   خوارزميات هندسية تحسب النتائج وفق قوانين دقيقة ومؤكدة (مثل تحليل الدوائر المنطقية، جداول الحقيقة، تبسيط التعبيرات البوليانية، التحقق من تكافؤ الدوائر، والحسابات الهندسية). هذه المهام لا تحتاج إلى تدريب شبكة عصبية ولا يجوز حلها بالذكاء الاصطناعي الاحتمالي.
2. **Machine Learning Engine (From Scratch in C11):**
   محرك شبكات عصبية مبني بالكامل بلغة C القياسية للمهام التي تتطلب التعرف على الأنماط أو التصنيف أو تحليل بيانات الحساسات (مثل تشخيص أعطال المحركات).
3. **Pretrained AI Models (Future Isolated Integration):**
   إمكانية تشغيل نماذج مدرّبة مسبقاً عبر واجهة تكامل مستقلة (**Model Adapter**) في المراحل المتقدمة، مع اشتراط التحقق من توافق البنية والصيغة والترخيص وبيئة التشغيل قبل اعتماد أي محرك تشغيل خارجي (مثل ONNX Runtime).

---

## 3. System Architecture

### 3.1 Architectural Layers

| Layer | Responsibility |
|---|---|
| **Core System** | إدارة الذاكرة الآمنة، رموز الأخطاء (`SneStatus`)، الأنواع المشتركة (`sne_real`)، الرياضيات الأساسية، ونظام الاختبارات |
| **Engineering Engines** | محركات هندسية حتمية مستقلة: يبدأ بـ `Digital Logic Engine`، ويتوسع لاحقاً إلى Electrical وMechanical وControl وMechatronics |
| **AI Engines** | محرك الشبكات العصبية (`Neural Network Engine`)، محرك الاستدلال (`Inference Engine`)، وإدارة النماذج وواجهات النماذج المدرّبة مسبقاً |
| **Verification System** | التحقق من صحة الحسابات، اكتشاف أخطاء التوصيل والمنطق، ومقارنة مخرجات النماذج بالقواعد الهندسية |
| **Intelligence Orchestrator** | توجيه طلب المستخدم إلى المحرك المناسب (خوارزمية حتمية أو تعلم آلي) ودمج التحقق قبل إخراج النتيجة |
| **CLI / Interface** | واجهة تفاعلية آمنة لإدخال المسائل وعرض النتائج وجداول الحقيقة وإدارة النماذج |

### 3.2 Repository Structure (Current vs. Target)

**الحالة الفعلية الحالية المنجزة (أثناء Gate 3 — بعد إنجاز البوابات المنطقية السبع):**

```text
SAIF-Neural-Engine/
├── include/
│   ├── core/
│   │   ├── sne_core.h
│   │   ├── sne_error.h
│   │   ├── sne_memory.h
│   │   └── math_ops.h
│   ├── ai/
│   │   └── nn_types.h
│   ├── engineering/
│   │   ├── digital_logic.h
│   │   ├── truth_table.h
│   │   ├── boolean_expression.h
│   │   ├── boolean_equivalence.h
│   │   └── boolean_simplification.h
│   ├── sne_types.h
│   └── sne_types.h.bak          # نسخة احتياطية (مقترح حذفها عند التنظيف)
├── src/
│   ├── core/
│   │   ├── sne_error.c
│   │   ├── sne_memory.c
│   │   └── math_ops.c
│   ├── engineering/
│   │   └── digital_logic/
│   │       ├── digital_logic.c
│   │       ├── truth_table.c
│   │       ├── boolean_expression.c
│   │       ├── boolean_equivalence.c
│   │       └── boolean_simplification.c
│   └── main.c
├── tests/
│   ├── test_error.c
│   ├── test_memory.c
│   ├── test_math.c
│   ├── test_digital_logic.c
│   ├── test_truth_table.c
│   ├── test_boolean_expression.c
│   ├── test_boolean_equivalence.c
│   └── test_boolean_simplification.c
├── tools/
├── data/
├── models/
├── docs/
│   └── PROJECT_SPEC.md
└── Makefile
```

> **ملاحظة صيانة (Housekeeping):** يوجد حالياً في جذر المشروع مجلد زائد ناتج عن خطأ إملائي باسم `insclude/`، بالإضافة إلى الملف الاحتياطي `include/sne_types.h.bak`، ويُوصى بحذفهما قبل استكمال المراحل القادمة للحفاظ على نظافة المستودع.

**الهيكل المعياري المستهدف (يُنشأ تدريجياً حسب البوابات):**

```text
SAIF-Neural-Engine/
├── include/
│   ├── core/            # الأنواع المشتركة، الأخطاء، الذاكرة، الرياضيات الأساسية
│   ├── engineering/     # ترويسات المحركات الهندسية (يبدأ بـ digital_logic)
│   ├── ai/              # ترويسات الشبكات العصبية، التدريب، الحفظ، المحولات
│   └── interfaces/      # واجهات التنسيق (Orchestrator) وواجهة الأوامر (CLI)
├── src/
│   ├── core/
│   ├── engineering/
│   │   └── digital_logic/
│   ├── ai/
│   │   ├── neural_network/
│   │   ├── inference/
│   │   └── model_manager/
│   ├── interfaces/
│   └── main.c
├── tests/
├── tools/               # سكربتات Python المساعدة فقط
├── data/
├── models/
├── docs/
│   └── PROJECT_SPEC.md
└── Makefile
```

> **قاعدة التنفيذ التدريجي:** لا تُنشأ المجلدات الفرعية الفارغة دفعة واحدة؛ بل يُنشأ كل مجلد وملف عند الوصول إلى البوابة التي تحتاج إليه.

---

## 4. Technical Standards & Build Environment

### 4.1 Languages & Tooling

- **Core Language:** C — **ISO C11** باستخدام **Standard C Library** فقط في النواة والمحركات المبنية من الصفر.
- **Standard Headers المتوقعة:** `<stdio.h>`, `<stdlib.h>`, `<stdint.h>`, `<stddef.h>`, `<math.h>`, `<string.h>`, `<float.h>`, `<time.h>` (وتُضاف رؤوس أخرى عند الحاجة الفعلية فقط).
- **Python Policy:** يُسمح باستخدام Python داخل مجلد `tools/` فقط لتجهيز البيانات، التوحيد (**Normalization**)، التحويل الثنائي، الاختبارات المرجعية، أو أدوات تحويل النماذج. **يُمنع** استخدام Python كبديل عن محرك C الأساسي.
- **OS & Compiler:** Windows 10 + Visual Studio Code + MinGW-w64 / GCC.
- **Build Tool:** `mingw32-make` (الأمر `make` غير متوفر مباشرةً بالاسم المعتاد في بيئة المستخدم الحالية).
- **Numerical Precision Abstraction:**
  ```c
  typedef double sne_real;
  ```
  (يمكن تحويله مستقبلاً إلى `float` بسطر واحد لتطبيقات TinyML).

### 4.2 Compiler Flags & Build Commands

يجب تفعيل التحذيرات الصارمة `-Wall -Wextra -Wpedantic` والالتزام بصفر تحذيرات عند البناء:

- **Standard Build & Test via `Makefile`:**
  ```powershell
  mingw32-make clean
  mingw32-make test
  mingw32-make
  ```
- **Release Build (عند الحاجة):**
  ```powershell
  gcc -std=c11 -Wall -Wextra -Wpedantic -O2 -Iinclude src/*.c src/core/*.c src/engineering/digital_logic/*.c -o saif_engine.exe -lm
  ```

### 4.3 `Makefile` Status (Updated in Gate 3)

تم تحديث `Makefile` واختباره بنجاح ليشمل محرك المنطق الرقمي:

1. **ملفات المصدر (`SRC`):** يشمل `src/*.c` و`src/core/*.c` و`src/engineering/digital_logic/*.c`.
2. **مراقبة الترويسات (`HEADERS`):** يراقب `include/*.h` و`include/core/*.h` و`include/ai/*.h` و`include/engineering/*.h` لإعادة البناء تلقائياً عند تعديل أي ملف `.h`.
3. **الاختبارات الوحدوية (`TEST_BINS` وهدف `test`):** يبني ويشغّل ثمانية برامج اختبار مستقلة تلقائياً: `test_error.exe`، `test_memory.exe`، `test_math.exe`، `test_digital_logic.exe`، `test_truth_table.exe`، `test_boolean_expression.exe`، `test_boolean_equivalence.exe`، و`test_boolean_simplification.exe`.
4. **التنظيف (`clean`):** متوافق مع Windows عبر `cmd /C "if exist ... del /Q ..."` ويشمل حذف الثنائيات الثمانية وجميع ملفات البناء التنفيذية.
5. **قاعدة المسافات:** الالتزام بمحرف **Tab** حقيقي قبل جميع أوامر الأهداف لتجنب خطأ `missing separator`.

---

## 5. Core & Engineering Data Structures

تم فصل الأنواع المشتركة عن هياكل الشبكات العصبية في Gate 2، وأُضيفت أنواع محرك المنطق الرقمي في Gate 3:

### 5.1 Core Types (`include/core/sne_core.h`)

يحتوي على الأنواع المشتركة لجميع محركات المنصة:

```c
typedef double sne_real;

typedef enum {
    SNE_OK = 0,
    SNE_ERR_NULL_PTR,
    SNE_ERR_ALLOC_FAILED,
    SNE_ERR_INVALID_ARG,
    SNE_ERR_FILE_IO,
    SNE_ERR_INVALID_FORMAT,
    SNE_ERR_OUT_OF_RANGE,
    SNE_ERR_OVERFLOW,
    SNE_ERR_LOGIC_CYCLE
} SneStatus;
```

### 5.2 Neural Network Types (`include/ai/nn_types.h`)

يحتوي على هياكل الشبكات العصبية (`ActivationType`، `Layer`، `Network`) تمهيداً لاستخدامها في Gate 5.

### 5.3 Compatibility Header (`include/sne_types.h`)

يضمّن `core/sne_core.h` و`ai/nn_types.h` للحفاظ على توافق الملفات القديمة (مع نسخة احتياطية `include/sne_types.h.bak`).

### 5.4 Digital Logic Types (`include/engineering/digital_logic.h`)

تم تعريف مستويات المنطق الرقمي واعتماد أسلوب موحد لفصل حالة التنفيذ (`SneStatus`) عن نتيجة البوابة (`SneLogicLevel *result`):

```c
typedef enum {
    SNE_LOGIC_LOW = 0,
    SNE_LOGIC_HIGH = 1
} SneLogicLevel;
```

---

## 6. Memory Management & Safety Rules (Mandatory Across All Gates)

تُطبّق هذه القواعد على جميع المحركات دون استثناء:

1. فحص نتيجة كل `malloc` و`calloc` و`realloc` (واستخدام `sne_alloc` / `sne_calloc` عند التخصيص).
2. تحرير الذاكرة المحجوزة جزئياً فوراً عند فشل أي عملية إنشاء.
3. توفير دالة تحرير مخصصة لكل هيكل ديناميكي وإعادة المؤشرات المحررة إلى `NULL` عبر `SNE_SAFE_FREE`.
4. منع التخصيص الديناميكي داخل حلقات الحساب المتكررة (`forward_pass`، `train_sample`، أو حلقات المحاكاة السريعة).
5. إعادة استخدام المخازن المؤقتة (**Buffers**) المحجوزة مسبقاً.
6. التحقق من جميع المؤشرات (`NULL`) والأبعاد والحدود قبل الوصول للمصفوفات.
7. التحقق من **Integer Overflow** قبل حساب أحجام التخصيص (`sne_check_mul_overflow`).
8. استخدام **Input Parsing** آمن في CLI (`fgets` مع `strtol`/`strtod`) وتجنب `scanf` غير الآمن.
9. رفض الملفات التالفة أو غير المتوافقة مع تحرير كامل الموارد قبل إرجاع رمز الخطأ.

### 6.1 Memory Contract for `SneBooleanExpression`

ينطبق العقد التالي على **`sne_boolean_expression_generate`** و**`sne_boolean_simplify_sop`** معاً، وهو منصوص عليه في `include/engineering/boolean_expression.h` و`include/engineering/boolean_simplification.h`:

> The output expression must be initialized to zero or be a valid `SneBooleanExpression` previously created by SNE.

أي أن الوسيط `out_expression` يجب أن يكون مهيأً بصفر (`= {0}` أو `memset`) أو تعبيراً صالحاً أنشأته SNE سابقاً. الدالتان تحرّران المحتوى القديم عبر `sne_boolean_expression_destroy` قبل استبداله بالنتيجة الجديدة، في الحالات الثلاث: الدالة الثابتة LOW، والدالة الثابتة HIGH، والحالة العامة.

### 6.2 Failure Semantics

عند فشل أي من الدالتين يبقى التعبير القديم دون تغيير: لا يُحرَّر ولا يُعاد تعيينه. تخصيص الذاكرة يتم في متغير محلي (`result` في `sne_boolean_simplify_sop`، و`literals` في `sne_boolean_expression_generate`)، ولا يُسنَد إلى `out_expression` إلا عند النجاح. مسارات الفشل تحرّر المحلي فقط وتعيد رمز الخطأ الأصلي.

كذلك يُفحص كل استدعاء لـ `sne_calloc` فوراً بعد تنفيذه، حتى لا يطمس استدعاء لاحق كود خطأ التخصيص الأول.

### 6.3 Simplification Minimality Limitation

يستخدم `sne_boolean_simplify_sop` تغطية **Greedy** لـ Prime Implicants: يختار في كل خطوة الـ Prime الذي يغطي أكبر عدد من الـ minterms غير المغطاة. هذه التغطية **لا تضمن الحد الأدنى** لعدد المصطلحات في التعبير الناتج؛ فهي إرشادية (heuristic) وليست حلاً أمثل. ما يضمنه التنفيذ هو التكافؤ المنطقي مع الدالة الأصلية، وليس الحجم الأدنى.

### 6.4 Known Risks

1. **فشل التخصيص لم يُختبر تنفيذياً.** لا توجد نقطة حقن في `sne_memory.c` لفرض إرجاع `NULL` من `sne_calloc`، وأكبر تخصيص ممكن في هذه الوحدات لا يقترب من حدود الذاكرة. فروع معالجة `SNE_ERR_ALLOC_FAILED` مُراجعة بالقراءة فقط.
2. **ASan غير متاح مع TDM-GCC 5.1.0.** محاولة البناء بـ `-fsanitize=address` تفشل عند الربط (`cannot find -lasan`). التحقق من التسريب يتم بعدّاد تخصيص عبر `-Wl,--wrap=malloc,--wrap=calloc,--wrap=free,--wrap=realloc`، وهو يغطي التخصيص والتحرير ولا يغطي تجاوز حدود المخازن.
3. **فروع خطأ غير قابلة للوصول عملياً** (مثل فشل `sne_truth_table_get_output` لصف داخل `num_rows` بعد التحقق من الجدول، وفرع `sne_check_mul_overflow` الذي يتطلب تجاوز `SIZE_MAX`) مُراجعة بالقراءة فقط.

---

## 7. Master Roadmap — Gated Implementation (v1.1)

لا يتم الانتقال إلى أي بوابة قبل تحقيق معايير الخروج (**Exit Criteria**) للبوابة الحالية فعلياً.

### Gate 1 — Project Foundation ✅ (COMPLETED)

**المنجز فعلياً والمُتحقق منه:**

- التحقق من توفر `GCC` و`mingw32-make` على Windows 10.
- إنشاء المجلد `C:\Users\Owner\SAIF-Neural-Engine` والمجلدات السبعة (`include/`، `src/`، `tests/`، `tools/`، `data/`، `models/`، `docs/`).
- كتابة `Makefile`، و`include/sne_types.h`، و`src/main.c`.
- تشخيص وحل خطأ `Makefile:16: *** missing separator` (استخدام Tab حقيقي).
- نجاح البناء بأمر `mingw32-make` بصفر أخطاء وصفر تحذيرات (`-std=c11 -Wall -Wextra -Wpedantic -g`).
- نجاح تشغيل `.\saif_engine.exe` وظهور رسالة تهيئة المحرك.

---

### Gate 2 — Core System & Engineering Mathematics ✅ (COMPLETED)

**المنجز فعلياً والمُتحقق منه (51/51 Unit Tests — 0 Warnings):**

1. **إعادة تنظيم الأنواع الأساسية (Separation of Responsibilities):**
   - إنشاء `include/core/sne_core.h` (`sne_real` و`SneStatus` الموسّع بـ 9 رموز).
   - إنشاء `include/ai/nn_types.h` (`ActivationType`, `Layer`, `Network`).
   - تحويل `include/sne_types.h` إلى Compatibility Header.
2. **نظام إدارة الأخطاء (`Error Handling System`):**
   - تنفيذ `include/core/sne_error.h` و`src/core/sne_error.c` مع دالة `sne_status_to_string()`.
   - اختبار `tests/test_error.c`: اجتياز **11/11** اختباراً (تشمل جميع الرموز والرموز غير المعروفة).
3. **وحدة إدارة الذاكرة الآمنة (`Memory Management`):**
   - تنفيذ `include/core/sne_memory.h` و`src/core/sne_memory.c`: دوال `sne_check_mul_overflow()`، `sne_alloc()`، `sne_calloc()`، وماكرو `SNE_SAFE_FREE(ptr)`.
   - اختبار `tests/test_memory.c`: اجتياز **15/15** اختباراً (التخصيص، التصفير، التحرير الآمن، التحرير المكرر، رفض الصفر، واكتشاف Integer Overflow).
4. **وحدة الرياضيات الأساسية (`Engineering Mathematics`):**
   - تنفيذ `include/core/math_ops.h` و`src/core/math_ops.c`:
     - دوال أساسية: `sne_abs`, `sne_min`, `sne_max`, `sne_clamp`.
     - تحقق ومقارنة عددية: `sne_is_finite`, `sne_almost_equal` (Absolute Tolerance حالياً).
     - الضرب النقطي الآمن: `sne_dot_product` مع رفض القيم غير المنتهية واكتشاف التجاوز العددي.
     - مولد عشوائي حتمي (32-bit LCG بـ `Seed` ثابت): `sne_rng_seed`, `sne_rng_unit`, `sne_rng_uniform` (محمي ضد تجاوز المجال حتى `[-DBL_MAX, DBL_MAX]`), و`sne_rng_normal` (Box–Muller مع فحص القيم غير المنتهية والتجاوز العددي).
   - اختبار `tests/test_math.c`: اجتياز **25/25** اختباراً.
5. **تحديث نظام البناء (`Makefile`):**
   - إضافة تتبع ملفات `.h`، دعم `src/core/*.c`، هدف `mingw32-make test`، وتنظيف آمن عبر `cmd /C`.
   - التحقق النهائي عبر `mingw32-make clean` ثم `mingw32-make` ثم `mingw32-make test`: بناء نظيف بصفر تحذيرات ونجاح **51/51** اختباراً.

---

### Gate 3 — Digital Logic Engine (MVP 1 — Core Logic) ✅ (COMPLETED)

**الهدف:** بناء أول محرك هندسي حتمي حقيقي داخل المنصة.

#### ما تم إنجازه والتحقق منه فعلياً (Stage 3.1 — Core Logic Gates):

- [x] **إنشاء الهيكل الهندسي:** إنشاء مجلدي `include/engineering/` و`src/engineering/digital_logic/`.
- [x] **تصميم واجهة المنطق الرقمي (`include/engineering/digital_logic.h`):** تعريف `SneLogicLevel` (`SNE_LOGIC_LOW`, `SNE_LOGIC_HIGH`) واعتماد `SneStatus` كقيمة إرجاع مع تمرير الناتج عبر `SneLogicLevel *result`.
- [x] **تنفيذ البوابات المنطقية السبع (`src/engineering/digital_logic/digital_logic.c`):** تنفيذ `sne_logic_and`، `sne_logic_or`، `sne_logic_not`، `sne_logic_nand`، `sne_logic_nor`، `sne_logic_xor`، و`sne_logic_xnor`، مع دالتي تحقق داخليتين (`static`): `sne_logic_validate_binary` و`sne_logic_validate_unary` لإرجاع `SNE_ERR_INVALID_ARG` و`SNE_ERR_NULL_PTR` دون تعديل النتيجة عند الفشل.
- [x] **اختبارات الوحدة (`tests/test_digital_logic.c`):** استخدام مؤشر الدوال `BinaryGate` وتغطية **28/28** حالة تحقق:
  - جداول الحقيقة للبوابات الثنائية الست: **6/6** (كل اختبار يتحقق من الحالات الأربع).
  - التحقق من المدخلات غير الصالحة و`NULL` وثبات النتيجة للبوابات الثنائية: **18/18**.
  - اختبارات بوابة `NOT` ومدخلاتها: **4/4**.
- [x] **دمج `Makefile` والبناء النظيف:** تحديث `SRC` و`HEADERS` و`TEST_BINS` و`test` و`clean`، واجتياز **79/79** اختباراً إجمالياً (Gate 2 + Gate 3.1) مع بناء ناجح لـ `saif_engine.exe` بصفر أخطاء وصفر تحذيرات GCC.

#### تقدم Gate 3 — المراحل المنفذة والمتبقية (حسب التسلسل المعتمد):

- [x] **Stage 3.2 — Basic Combinational Building Blocks (Half Adder & Full Adder):** تنفيذ واختبار دائرتي **Half Adder** و**Full Adder** باستخدام البوابات الأساسية، مع التحقق من جداول الحقيقة والمدخلات والمؤشرات.
- [x] **Stage 3.3 — Truth Table Generation:** توليد جداول الحقيقة تلقائياً ضمن الحد المدعوم `SNE_TRUTH_TABLE_MAX_INPUTS`، مع معالجة الذاكرة وأخطاء callback والتحقق من حدود الصفوف والأعمدة.
- [x] **Stage 3.4 — Boolean Expressions (SOP / POS):** توليد وتقييم الصيغتين القانونيتين Canonical SOP وCanonical POS من جدول الحقيقة؛ اختبار مستقل **94/94 PASSED**.
- [x] **Stage 3.5 — Boolean Equivalence Checking:** التحقق الحتمي من تكافؤ تعبيرين أو دالتين منطقيتين بمقارنة النتائج لجميع صفوف جدول الحقيقة؛ اختبار مستقل **7 passed, 0 failed**.
- [x] **Stage 3.6 — Boolean Simplification (Quine–McCluskey):** تنفيذ خوارزمية **Quine–McCluskey** لاستخراج Prime Implicants، ثم تغطية **Greedy** لاختيار المصطلحات، مع التحقق من تكافؤ الناتج المبسط مع الدالة الأصلية؛ اختبار مستقل **289 passed, 0 failed**.

**Exit Criteria:** اختبار مستقل يتحقق من صحة جميع البوابات السبع، ودائرتي Half Adder وFull Adder، وتوليد جداول الحقيقة، وتمثيل التعبيرات البوليانية، والتحقق من التكافؤ، وتبسيط الدوال (Quine–McCluskey)، مع صفر تحذيرات GCC، وبناء وتشغيل ناجح لـ `saif_engine.exe`.

#### Gate 3 Exit Verification (December 13, 2026)

- **Main Engine Build:** PASSED — `mingw32-make clean` ثم `mingw32-make`، بناء نظيف بصفر أخطاء وصفر تحذيرات GCC.
- **Main Engine Runtime:** PASSED — `.\saif_engine.exe` طُبع `SAIF Neural Engine initialized.` و`EXIT=0`.
- **Unit Tests:** جميع الثنائيات الثمانية اجتازت بـ 504 فحصاً و0 فشل.
- **Gate 3 Status:** Completed.

---

### Gate 4 — Circuit Representation & Analysis (MVP 1 — Complete)

**الهدف:** تمثيل الدائرة التوافقية كشبكة مكونات وتوصيلات (**Directed Acyclic Graph**) وتحليلها.

**المهام:**

- تعريف مكونات الدائرة (`Inputs`, `Outputs`, `Gates`, `Wires/Nodes`).
- تحليل تدفق الإشارات (**Topological Evaluation**) ومحاكاة الدائرة.
- طبقة التحقق الهندسي (**Verification**): اكتشاف أخطاء التوصيل مثل المداخل المعلّقة (**Floating Inputs**)، وتعارض المخارج، والحلقات التوافقية غير الصالحة (**Combinational Loops**).
- واجهة اختبار عملية تمكّن المستخدم من تعريف دائرة واستخراج جدول الحقيقة وتعبيرها المبسط.

**Exit Criteria:** بناء ومحاكاة دائرة توافقية متعددة البوابات بنجاح، ورفض دائرة بها خطأ توصيل أو حلقة غير صالحة برسالة خطأ واضحة.

---

### Gate 5 — Machine Learning Engine (From Scratch in C11 — MVP 2)

**الهدف:** بناء محرك الشبكات العصبية الكامل (نواة الإصدار `v1.0` الرياضية والبرمجية) كوحدة مستقلة داخل `ai/neural_network/`.

#### 5.1 Memory Layout

تُخزن الأوزان باستخدام **Flat 1D Contiguous Arrays** بدل المصفوفات متعددة الأبعاد، مع الفهرسة:

```c
weights[out * input_size + in]
```

#### 5.2 Mathematical Foundation (Mandatory)

- **Forward Propagation:**
  $$z_j^{(l)} = \sum_i W_{j,i}^{(l)} a_i^{(l-1)} + b_j^{(l)}, \qquad a_j^{(l)} = f\left(z_j^{(l)}\right)$$
- **Activation Functions:**
  - **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$, $\quad \sigma'(z) = a(1 - a)$
  - **ReLU:** $\text{ReLU}(z) = \max(0, z)$, $\quad \text{ReLU}'(z) = 1$ إذا كان $z > 0$ وإلا $0$
  - **Numerically Stable Softmax:**
    $$\text{Softmax}(z_i) = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$
- **Weight Initialization (مع `biases = 0.0` و`Seed` ثابت):**
  - **He** (لطبقات `ACT_RELU`): $\sigma = \sqrt{\frac{2}{n_{\text{in}}}}$ (توزيع طبيعي عبر **Box–Muller**)، أو النسخة المنتظمة $a_{\text{He}} = \sqrt{\frac{6}{n_{\text{in}}}}$.
  - **Xavier / Glorot** (لطبقات `ACT_SIGMOID` و`ACT_SOFTMAX`): $\sigma = \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$ (عبر **Box–Muller**)، أو النسخة المنتظمة $a_{\text{Xavier}} = \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$.
- **Loss & Output Gradient Coupling ($\delta^{(L)}$):**
  - **Sigmoid + MSE (بوابة XOR):**
    $$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2, \qquad \delta_i^{(L)} = \frac{2}{n}(\hat{y}_i - y_i) a_i(1 - a_i)$$
  - **Sigmoid + BCE** و**Softmax + CE:**
    $$\delta_i^{(L)} = \hat{y}_i - y_i$$
  > **تحذير هندسي:** يُمنع تعميم الاختصار $\delta_i^{(L)} = \hat{y}_i - y_i$ على MSE أو أي اقتران آخر غير `(Sigmoid + BCE)` و`(Softmax + CE)`.
- **Backpropagation & Online SGD:**
  $$\delta_j^{(l)} = f'\left(z_j^{(l)}\right) \sum_k W_{k,j}^{(l+1)} \delta_k^{(l+1)}, \qquad \frac{\partial L}{\partial W_{j,i}^{(l)}} = \delta_j^{(l)} a_i^{(l-1)}, \qquad \frac{\partial L}{\partial b_j^{(l)}} = \delta_j^{(l)}$$
  $$W \leftarrow W - \eta \frac{\partial L}{\partial W}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

#### 5.3 Binary Model Serialization (`.sne`)

- **Header:** `Magic` (`char[4]` = `"SNE1"`), `Format Version` (`uint32_t`), `Real Size` (`uint32_t`), `Number of Layers` (`uint32_t`).
- **Per Layer:** `Input Size` (`uint32_t`), `Output Size` (`uint32_t`), `Activation Type` (`uint32_t`), `Weights` (`sne_real[output_size * input_size]`), `Biases` (`sne_real[output_size]`).
- **Safety:** يُمنع حفظ `struct` مباشرة بـ `fwrite` بسبب Padding/Alignment/Endianness. يجب التحقق عند التحميل من `Magic` و`Version` و`Real Size` و`Integer Overflow` واكتمال `fread` وترابط الأبعاد (`layers[k].input_size == layers[k - 1].output_size`)، ورفض الملفات التالفة بـ `SNE_ERR_INVALID_FORMAT` بعد تحرير أي ذاكرة محجوزة.

**Exit Criteria:**

1. تدريب شبكة `2 -> 4 -> 1` على مسألة **XOR** بـ `Seed` وإعدادات موثقة وهبوط `Loss` إلى أقل من `0.01`.
2. حفظ النموذج في `models/xor.sne` وإعادة تحميله في تشغيل جديد مع تطابق التوقعات.
3. اختبار ملف `.sne` تالف أو غير مترابط الأبعاد والتأكد من رفضه بأمان دون تسريب ذاكرة.

#### Gate 5 Stage Plan (December 17, 2026)

| Stage | Scope | Files (planned) |
|---|---|---|
| 5.1 | Network core: create/destroy, flat layout, validation | `neural_network.h`, `network.c`, `test_network.c` |
| 5.2 | Activations and forward propagation | `activation.c`, `forward.c` |
| 5.3 | He / Xavier initialization with a fixed seed | `init.c` |
| 5.4 | Loss, output-gradient coupling, backprop, online SGD | `loss.c`, `backprop.c` |
| 5.5 | Binary .sne save/load with validation | `serialize.c` |
| 5.6 | XOR training demo and Gate 5 exit review | `xor_demo.c` |
| 5.7 | Model round trip: save, reload, bit-for-bit compare, corrupt rejection | `model_roundtrip.h`, `model_roundtrip.c`, `test_model_roundtrip.c` |

Stage 5.1 — Network Core (scope):
- Create a Network from an array of layer sizes and an array of ActivationType. Every Layer gets `weights[output_size * input_size]`, `biases[output_size]`, `z`, `a` and `delta`, all zero-initialized and all checked after allocation.
- A failed allocation at any point frees everything already allocated and returns the error; the output Network is zero-initialized first.
- Destroy frees every buffer through SNE_SAFE_FREE and is safe on a zeroed Network.
- Validation rejects NULL pointers, fewer than one layer, a zero size, size_t overflow in `output_size * input_size`, and an unknown ActivationType.
- Accessors for a weight by (layer, out, in) with bounds checking.
- Out of scope for 5.1: activations, forward pass, initialization, training, serialization.

Stage 5.1 acceptance: unit tests all PASS with zero warnings under `-Wall -Wextra -Wpedantic`, failure-injection tests for allocation paths, and no regression in the existing eleven test executables.

---

### Gate 6 — Pretrained Model Integration

**الهدف:** تمكين المنصة من تشغيل نماذج مدرّبة مسبقاً دون ربط النواة بمكتبة خارجية واحدة.

**المهام:**

- دراسة وتقييم محركات التشغيل (مثل ONNX Runtime وغيرها) من حيث دعم Windows وC11 والذاكرة والترخيص.
- تصميم واجهة عزل (**Model Adapter Interface**) داخل `include/ai/`.
- تحميل نموذج متوافق وتنفيذ `Inference` والتحقق من أبعاد الإدخال والإخراج قبل التشغيل.

**Exit Criteria:** تشغيل استدلال فعلي لنموذج متوافق عبر واجهة الـ Adapter مع رفض النماذج غير المتوافقة بأمان.

---

### Gate 7 — Engineering Intelligence Orchestrator

**الهدف:** بناء منسق يربط بين المحركات الحتمية ومحركات الذكاء الاصطناعي وطبقة التحقق.

**المهام:**

- تحديد نوع المهمة وتوجيهها للمحرك المناسب (مثلاً: الدوائر الرقمية إلى `Digital Logic Engine`، وتصنيف الحساسات إلى `ML Engine`).
- تمرير المخرجات عبر `Verification System` قبل عرضها.

**Exit Criteria:** تنفيذ سيناريو يوجّه فيه المنسّق مسألة منطقية ومسألة تصنيف إلى محركيهما الصحيحين مع تحقق موثّق.

---

### Gate 8 — Interactive CLI & Engineering Assistant

**الهدف:** توفير واجهة أوامر متكاملة وسهلة الاستخدام لإدارة المسائل الهندسية والنماذج.

**الوظائف:** إدخال الدوائر والمسائل المنطقية، عرض جداول الحقيقة، تدريب/حفظ/تحميل نماذج `.sne`، تشغيل التوقعات، وعرض إحصاءات البنية والذاكرة مع Input Parsing آمن.

**Exit Criteria:** إتمام دورة عمل كاملة لكل من محرك الدوائر الرقمية ومحرك الشبكات العصبية عبر CLI دون أعطال.

---

### Gate 9 — Domain Expansion, Real-World Datasets & Optimization

**الهدف:** توسيع المنصة إلى تطبيقات هندسية عملية وتحسين الأداء.

**المسارات المستقبلية:**

- **Mechatronics Track (الموصى به):** تصنيف حالة محرك كهربائي (`Temperature`, `Current`, `Vibration`, `RPM` -> `Normal`, `Maintenance Needed`, `Fault / Danger`) مع الالتزام بالأمانة العلمية وتسمية البيانات المولّدة صراحةً `Synthetic / Simulated Data`.
- **Additional Engineering Engines:** Electrical، Electronics، Mechanical، Control Systems.
- **ML & Performance Upgrades:** Mini-batch، Momentum، Adam، Gradient Checking، مولد عشوائي متقدم (Xorshift/PCG)، ونسخة **TinyML Inference-only** (`float` / `INT8`) للمتحكمات مثل ESP32 وSTM32.

---

## 8. Engineering Rules & Academic Integrity

1. لا تُستخدم مكتبات AI جاهزة داخل محرك التعلم الآلي المبني من الصفر في C11.
2. لا تُنفّذ المحركات الأساسية بلغة Python.
3. لا يُتجاوز أي Gate قبل بناء واختبار معايير الخروج الخاصة به فعلياً.
4. لا يُدّعى نجاح اختبار أو تُختلق أرقام دقة (`Accuracy`) أو زمن تنفيذ (`Inference Time`).
5. تُحافظ البنية على Modular Design وفصل المسؤوليات (**Separation of Concerns**).
6. تُفحص جميع المؤشرات والأبعاد والمدخلات، ولا يُوثق في أي ملف خارجي قبل التحقق منه.
7. يجب فهم الجانب الرياضي والمنطقي لكل وحدة لتكون جاهزة للمناقشة الأكاديمية.

---

## 9. Instructions for Any AI Assistant Continuing This Project

- **اللغة والأسلوب:** الشرح باللغة العربية مع إبقاء المصطلحات التقنية بالإنجليزية، وبأسلوب تدريجي مناسب لمن يبني أساسياته في لغة C.
- **قبل كتابة أي كود جديد:** اشرح باختصار: (1) الهدف من الوحدة، (2) المصطلحات الجديدة، (3) الفكرة الرياضية أو المنطقية، (4) كيف تتحول إلى كود C، (5) كيف نختبرها.
- **عند كتابة أو تعديل ملف:** اذكر المسار الكامل للملف، ووظيفته، والكود كاملاً عند الحاجة، وأوامر البناء والتشغيل (`mingw32-make` و`.\saif_engine.exe`)، والنتيجة المتوقعة.
- **نزاهة التقدم:** لا تفترض إنجاز أي ملف غير مذكور في قسم الحالة الحالية، ولا تعد تصميم المشروع بالكامل دون طلب أو ضرورة هندسية واضحة، وانتظر تحقق المستخدم الفعلي قبل الانتقال للخطوة التالية.

---

## 10. Current Project Status

| Component / Gate | Status | Notes |
|---|---|---|
| Specification (`v1.1`) | Updated | Master Reference — Synced through Stage 4.3 verification (December 17, 2026) |
| Development Environment | **Verified** | Windows 10, VS Code, GCC (C11), `mingw32-make` |
| **Gate 1 — Project Foundation** | **Completed** | Initial structure, `Makefile`, compatibility types, `main.c` |
| **Gate 2 — Core System & Math** | **Completed** | Error (11/11), Memory (15/15), Math (25/25) |
| **Gate 3 — Digital Logic Engine** | **Completed** | Stages 3.1–3.6 completed; Digital Logic (41/41), Truth Table (22/22), Boolean Expression (94/94), Equivalence (7/7), Simplification (289/289), main build/runtime passed (EXIT=0, December 13, 2026) |
| Gate 4 — Circuit Analysis | Completed | Stages 4.1 to 4.3 completed; Circuit (65/65), Simulation (117/117), Verification (103/103), main build passed (December 17, 2026) |
| **Gate 5 — ML Engine (C11)** | **Completed** | Stages 5.1–5.7 completed; Model Round Trip (59/59), exit review report passed, main build passed (December 18, 2026) |
| **Gate 6 — Pretrained Models** | Next | Adapter interface & runtime evaluation |
| **Gate 7 — Orchestrator** | Not Started | Task routing & Verification integration |
| **Gate 8 — Interactive CLI** | Not Started | Unified safe user interface |
| **Gate 9 — Expansion & TinyML** | Not Started | Mechatronics tracks & optimization |

### Next Official Action — Gate 6 (Pretrained Model Integration)

Gate 4 Exit Review — Closed (December 17, 2026): the gate was closed after a clean build with zero GCC warnings, a successful full engine build with `circuit_verify.c` linked in, and 789 checks across eleven test executables with zero failures.

Gate 5 Exit Review — Closed (December 18, 2026): the gate was closed after a clean build with zero GCC warnings, 59/59 model round trip checks, and an exit review report that reported 17 parameters, a 176-byte model file, bit-for-bit identical outputs after reloading, 4/4 correct before and after, and a rejected corrupt file.

Gate 5 — Machine Learning Engine (From Scratch in C11 — MVP 2) — completed:
- Flat 1D contiguous weight storage with the index `weights[out * input_size + in]`.
- Forward propagation, Sigmoid / ReLU / numerically stable Softmax, and He / Xavier initialization with a fixed seed.
- Backpropagation with online SGD, keeping the output-gradient coupling specific to each (activation, loss) pair.
- Binary `.sne` serialization with a validated header and rejection of corrupt or dimensionally inconsistent files.

Gate 6 — Pretrained Model Integration (next):
- Evaluate runtimes (ONNX Runtime and others) for Windows, C11, memory and licence.
- Design the Model Adapter Interface inside `include/ai/`.
- Load a compatible model, run inference, and validate input and output dimensions before execution.

**Gate 3 Exit Review — Closed:** تم إغلاق البوابة بتاريخ December 13, 2026 بعد بناء نظيف بلا تحذيرات وتشغيل ناجح لـ `saif_engine.exe` بـ `EXIT=0`، واجتياز 504 فحصاً في الثنائيات الثمانية.

**Pre-step — Makefile cleanup consistency:** تم التحقق من أن هدف `clean` يزيل جميع عناصر `TEST_BINS` الثمانية. أوامر التحقق المعتمدة:

```powershell
mingw32-make clean
mingw32-make test
mingw32-make
.\saif_engine.exe
```

Gate 4 scope — completed and verified:

- تعريف مكونات الدائرة (`Inputs`, `Outputs`, `Gates`, `Wires/Nodes`).
- تحليل تدفق الإشارات (**Topological Evaluation**) ومحاكاة الدائرة.
- طبقة التحقق الهندسي (**Verification**): اكتشاف المداخل المعلّقة (**Floating Inputs**)، وتعارض المخارج، والحلقات التوافقية غير الصالحة (**Combinational Loops**).
- واجهة اختبار عملية تمكّن المستخدم من تعريف دائرة واستخراج جدول الحقيقة وتعبيرها المبسط.

**ملاحظة على Stage 3.6:** التبسيط يستخدم تغطية Greedy ولا يضمن الحد الأدنى لعدد المصطلحات. أي ادعاء بأمثلية الناتج غير مدعوم بهذا التنفيذ؛ المضمون هو التكافؤ المنطقي فقط.

---

> **Build the Core. Understand the Math & Logic. Verify Every Step. Scale with Purpose.**

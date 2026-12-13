

#include "engineering/boolean_expression.h"
#include "core/sne_memory.h"

static int sne_boolean_is_valid_level(SneLogicLevel level)
{
return level == SNE_LOGIC_LOW || level == SNE_LOGIC_HIGH;
}

static int sne_boolean_is_valid_form(SneBooleanForm form)
{
return form == SNE_BOOLEAN_SOP || form == SNE_BOOLEAN_POS;
}

void sne_boolean_expression_destroy(
SneBooleanExpression *expression
)
{
if (expression == NULL) {
return;
}

SNE_SAFE_FREE(expression->literals);

expression->form = SNE_BOOLEAN_SOP;
expression->num_inputs = 0U;
expression->num_terms = 0U;
}

SneStatus sne_boolean_expression_generate(
const SneTruthTable *table,
SneBooleanForm form,
SneBooleanExpression *out_expression
)
{
size_t row;
size_t col;
size_t selected_rows = 0U;
size_t literal_count = 0U;
size_t term_index = 0U;
SneStatus status;
SneBooleanLiteral *literals = NULL;

if (table == NULL || out_expression == NULL) {
return SNE_ERR_NULL_PTR;
}

if (!sne_boolean_is_valid_form(form)) {
return SNE_ERR_INVALID_ARG;
}

if (table->outputs == NULL ||
table->num_inputs == 0U ||
table->num_inputs > SNE_TRUTH_TABLE_MAX_INPUTS ||
table->num_rows == 0U) {
return SNE_ERR_INVALID_ARG;
}

/*
* Count minterms for SOP (output HIGH)
* or maxterms for POS (output LOW).
*/
for (row = 0U; row < table->num_rows; ++row) {
SneLogicLevel output;

status = sne_truth_table_get_output(
table,
row,
&output
);

if (status != SNE_OK) {
return status;
}

if (!sne_boolean_is_valid_level(output)) {
return SNE_ERR_INVALID_ARG;
}

if ((form == SNE_BOOLEAN_SOP &&
output == SNE_LOGIC_HIGH) ||
(form == SNE_BOOLEAN_POS &&
output == SNE_LOGIC_LOW)) {
++selected_rows;
}
}

/* Constant functions need no literal allocation. */
if (selected_rows == 0U) {
sne_boolean_expression_destroy(out_expression);
out_expression->form = form;
out_expression->num_inputs = table->num_inputs;
out_expression->num_terms = 0U;
return SNE_OK;
}

status = sne_check_mul_overflow(
selected_rows,
table->num_inputs,
&literal_count
);

if (status != SNE_OK) {
return status;
}

literals = sne_calloc(
literal_count,
sizeof(*literals),
&status
);

if (literals == NULL) {
return status;
}

for (row = 0U; row < table->num_rows; ++row) {
SneLogicLevel output;
int selected;

status = sne_truth_table_get_output(
table,
row,
&output
);

if (status != SNE_OK) {
SNE_SAFE_FREE(literals);
return status;
}

selected =
(form == SNE_BOOLEAN_SOP &&
output == SNE_LOGIC_HIGH) ||
(form == SNE_BOOLEAN_POS &&
output == SNE_LOGIC_LOW);

if (!selected) {
continue;
}

for (col = 0U; col < table->num_inputs; ++col) {
SneLogicLevel input;
SneBooleanLiteral literal;

status = sne_truth_table_get_input(
table,
row,
col,
&input
);

if (status != SNE_OK) {
SNE_SAFE_FREE(literals);
return status;
}

if (!sne_boolean_is_valid_level(input)) {
SNE_SAFE_FREE(literals);
return SNE_ERR_INVALID_ARG;
}

/*
* SOP:
* input HIGH -> positive literal
* input LOW -> negated literal
*
* POS:
* input LOW -> positive literal
* input HIGH -> negated literal
*/

if (form == SNE_BOOLEAN_SOP) {
literal = (input == SNE_LOGIC_HIGH)
? SNE_BOOLEAN_LITERAL_POSITIVE
: SNE_BOOLEAN_LITERAL_NEGATED;
} else {
literal = (input == SNE_LOGIC_LOW)
? SNE_BOOLEAN_LITERAL_POSITIVE
: SNE_BOOLEAN_LITERAL_NEGATED;
}

literals[
term_index * table->num_inputs + col
] = literal;
}

++term_index;
}

sne_boolean_expression_destroy(out_expression);
out_expression->form = form;
out_expression->num_inputs = table->num_inputs;
out_expression->num_terms = selected_rows;
out_expression->literals = literals;

return SNE_OK;
}

SneStatus sne_boolean_expression_evaluate(
const SneBooleanExpression *expression,
const SneLogicLevel *inputs,
SneLogicLevel *out_result
)
{
size_t term;
size_t col;

if (expression == NULL ||
inputs == NULL ||
out_result == NULL) {
return SNE_ERR_NULL_PTR;
}

if (!sne_boolean_is_valid_form(expression->form) ||
expression->num_inputs == 0U ||
expression->num_inputs > SNE_TRUTH_TABLE_MAX_INPUTS) {
return SNE_ERR_INVALID_ARG;
}

if (expression->num_terms > 0U &&
expression->literals == NULL) {
return SNE_ERR_NULL_PTR;
}

for (col = 0U; col < expression->num_inputs; ++col) {
if (!sne_boolean_is_valid_level(inputs[col])) {
return SNE_ERR_INVALID_ARG;
}
}

/*
* Identity values:
* SOP with no terms = LOW (0)
* POS with no clauses = HIGH (1)
*/
if (expression->num_terms == 0U) {
*out_result = (expression->form == SNE_BOOLEAN_SOP)
? SNE_LOGIC_LOW
: SNE_LOGIC_HIGH;

return SNE_OK;
}

if (expression->form == SNE_BOOLEAN_SOP) {
*out_result = SNE_LOGIC_LOW;

for (term = 0U; term < expression->num_terms; ++term) {
SneLogicLevel term_result = SNE_LOGIC_HIGH;

for (col = 0U; col < expression->num_inputs; ++col) {
SneBooleanLiteral literal =
expression->literals[
term * expression->num_inputs + col
];

SneLogicLevel value;

/*
* DONT_CARE means this variable does not
* affect the current product term.
*/
if (literal == SNE_BOOLEAN_LITERAL_DONT_CARE) {
continue;
}

if (literal == SNE_BOOLEAN_LITERAL_POSITIVE) {
value = inputs[col];
} else if (literal ==
SNE_BOOLEAN_LITERAL_NEGATED) {
value = (inputs[col] == SNE_LOGIC_HIGH)
? SNE_LOGIC_LOW
: SNE_LOGIC_HIGH;
} else {
return SNE_ERR_INVALID_ARG;
}

if (value == SNE_LOGIC_LOW) {
term_result = SNE_LOGIC_LOW;
break;
}
}

if (term_result == SNE_LOGIC_HIGH) {
*out_result = SNE_LOGIC_HIGH;
break;
}
}
} else {
*out_result = SNE_LOGIC_HIGH;

for (term = 0U; term < expression->num_terms; ++term) {
SneLogicLevel clause_result = SNE_LOGIC_LOW;

for (col = 0U; col < expression->num_inputs; ++col) {
SneBooleanLiteral literal =
expression->literals[
term * expression->num_inputs + col
];

SneLogicLevel value;

/*
* DONT_CARE means this variable does not
* affect the current sum clause.
*/
if (literal == SNE_BOOLEAN_LITERAL_DONT_CARE) {
continue;
}

if (literal == SNE_BOOLEAN_LITERAL_POSITIVE) {
value = inputs[col];
} else if (literal ==
SNE_BOOLEAN_LITERAL_NEGATED) {
value = (inputs[col] == SNE_LOGIC_HIGH)
? SNE_LOGIC_LOW
: SNE_LOGIC_HIGH;
} else {
return SNE_ERR_INVALID_ARG;
}

if (value == SNE_LOGIC_HIGH) {
clause_result = SNE_LOGIC_HIGH;
break;
}
}

if (clause_result == SNE_LOGIC_LOW) {
*out_result = SNE_LOGIC_LOW;
break;
}
}
}

return SNE_OK;
}
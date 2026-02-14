"""
Reference prompt templates for built-in evaluators.

These templates are provided for documentation and customization purposes.
The built-in evaluators already embed optimized versions of these prompts.
Override them by passing a custom ``prompt_template`` to
``ClassificationEvaluator``.
"""

FAITHFULNESS_PROMPT = """\
In this task, you will be presented with a query, some context and a response. \
The response is generated to the question based on the context. The response may \
contain false information. You must use the context to determine if the response \
to the question contains false information, if the response is unfaithful to the facts.

Your objective is to determine whether the response text contains factual information \
and is faithful to the context. An 'unfaithful' response refers to a response that \
is not based on the context or assumes information that is not available in the context.

Your response should be a single word: either 'faithful' or 'unfaithful', and it \
should not include any other text or characters.

'unfaithful' indicates that the response provides factually inaccurate information \
to the query based on the context.

'faithful' indicates that the response to the question is correct relative to the \
context, and does not contain made up information.

<data>
<query>{{input}}</query>
<context>{{context}}</context>
<response>{{output}}</response>
</data>

Is the response above faithful or unfaithful based on the query and context?
"""

CORRECTNESS_PROMPT = """\
You are an expert evaluator labeling model outputs for correctness. Your task is to \
assign a classification based on the following criteria:

<rubric>

CORRECT - The response:
- Provides accurate and complete information with no factual errors
- Addresses all parts of the question
- Is logically consistent with no contradictions
- Uses precise, domain-appropriate terminology
- Avoids ambiguous or misleading language

INCORRECT - The response contains any of:
- Factual errors or inaccuracies
- Incomplete or partial answers
- Misleading or ambiguous statements
- Incorrect terminology
- Logical inconsistencies
- Missing key information

</rubric>

<data>
<input>{{input}}</input>
<output>{{output}}</output>
</data>

Carefully read the input and output and check for factual accuracy and completeness. \
Focus on correctness of information rather than verboseness or style.

Is the output correct or incorrect?
"""

DOCUMENT_RELEVANCE_PROMPT = """\
You are comparing a document to a question and trying to determine \
if the document text contains information relevant to answering the \
question. Here is the data:

<data>
<question>{{input}}</question>
<document_text>{{document_text}}</document_text>
</data>

Compare the question above to the document text. You must determine \
whether the document text contains information that can answer the \
question. Please focus on whether the very specific question can be \
answered by the information in the document text. Your response must be \
either "relevant" or "unrelated". "unrelated" means that the document \
text does not contain an answer to the question. "relevant" means the \
document text contains an answer to the question.
"""

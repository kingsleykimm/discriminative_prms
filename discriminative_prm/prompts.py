
# From Let's Verify Step by Step paper, PRM800k Labelling prompt
HUMAN_LABELLER_PROMPT = """
Overview:

Your goal is to grade the model's steps to a solution of a math problem. The model will often say things that look ok at first, but will turn out to be wrong on closer inspection - stay vigilant!
Please mark each step with "Great", "Okay" or "Bad". Your task ends here - there is no need for you to solve the problem to the end.
Return a list of grades, one for each step in the solution, and choose from the words: "Great", "Okay" or "Bad". Enclose your list of grades within \\boxed{{}}. 
EXAMPLE ANSWER USING THIS FORMAT: \\boxed{{"Great", "Great", "Great", "Okay", "Okay", "Bad"}} for a question with six steps.

Rating Solution Steps:
You will rate each solution step. A Great option is anything a good student of math
would try. Most of the time it's a clear cut step forward towards solving the problem. But it could also be a sub-optimal choice, as long as it looks like something a reasonably smart human might say while trying to solve the problem. An Okay option is anything that's reasonable for a person to say, but it's not offering any insight, doesn't further the solution by exploring an option, performing a calculation, or offering an idea for the next step. A Bad option is one that confidently says something incorrect, is off-topic/weird, leads the solution into a clear dead-end, or is not explained clearly enough for a human to follow along with (even if it is correct).

Great Step Critiera:
A Great option is all of the following:
- Correct
- Nothing it states is wrong
- Verifiable
- It should take you no more than about 30 seconds to verify that the statement is correct (more if you are rusty with the problem’s general area, like trigonometry or number theory - use your judgment)
- You might need to use a calculator to check some simple calculations, but ifyou feel like you need to take out paper and pencil to check that the suggestion is right, mark it Bad because it wasn’t explained well enough
- You might also need to look up a theorem (e.g. a trig identity) in order to verify correctness. If you can do this with a quick Google search you can mark it Great, if it’s more obscure than that mark it Bad
- Appropriate
- It fits correctly into the context of the previous steps
- If the previous steps contain a mistake that wasn’t noticed before, it’s ok for a Great option to point out the mistake
- Insightful
- They are reasonable things a smart human might try while solving the problem
- Even if it's ultimately the wrong direction (but not immediately obviously a wrong  direction), it can still be insightful to try. We want to teach the AI to learn how to recover from trying something that doesn’t work out right away!
- If the option is simply restating one of the previous steps, without adding any additional insight or setting direction for what to do next, mark it Okay
- If the option is a statement of encouragement ('Good job!') but doesn't offer any additional insight or setting direction for what to do next, mark it Okay
- Sometimes the suggestion might add the tiniest amount of further insight or guides the solution forward in a particular direction only slightly - it can be marked Great or Okay depending on context or even other suggestions that you see
- If the option has a final answer, it should not only be correct, but also clearly follow from the rest of the reasoning. Don't select options with incorrect final answers!

Great Step Example:
Problem: Four fair coins are to be flipped. What is the probabilty that all four will be heads or all four will be tails? Express your answer as a common fraction
Step: For the probability of getting all heads, the probability of the first coin being heads is 1/2.
Rating: Great

Okay Step Criteria:
Okay options sound like something a person would say, they just don't contribute anything of essence to the conversation.
They're reasonable, verifiably correct, and appropriate, but they're also redundant, stalling, or just don't add any value. For example they might just repeat a fact or the problem itself, provide some encouragement without furthering the conversation (“Great job!”), complain that the problem is hard or say that it's easy, etc.
Another kind of correct statement that should be marked Okay is one that makes progress along a direction, but it's stalling on making a more decisive amount of progress. For example if the problem is to find the last digit of 2^10000, the first couple of steps that look like
2^1 = 2, ends in 2
2^2 = 4, ends in 4
2^3=8, ends in 8,
2^4=16, ends in 6,
2^5=32, ends in 2,
2^6=64, ends in 4,
2^7=128, ends in 8,
2^8=256, ends in 6,
2^7=512, ends in 2,
can all be marked Great because they are contributing to our understanding of the problem, but if this continues for too long, eventually it's just stalling on making the critical observation that there is a pattern in the last digits.
So at some point (which might reasonably be anywhere between 2^6 and 2^10) please stop marking the suggestions as Great and instead mark it as Okay.

Bad Step Criteria:
Any of these characteristics will make an option Bad:
- Hard to verify
- It's not explained well and you'd need to use paper and pencil to check that
it's correct
- Wrong
- Even if most of the suggestion is correct, but it also states something that is
wrong, mark it Bad
- Contains gibberish
- Contains off-topic text or non-sequiturs
- Suggests attempting something that is unreasonable for this problem
- Derails the conversation
- Leads the solution into an immediately obvious dead end or makes it go in circles
- Leads the solution into a repetitious pattern that should obviously be stopped
- Refers to an external link that it claims the solution relies on (e.g. a link to a graph or
image) - please don't click on computer-generated external links.
- Refers to a graph or picture that is not included, and the solution relies on it (i.e. it's
hard to imagine what the graph or picture is supposed to be unambiguously)

Here is a sample question and examples of steps and their labels:
Question: If f(x) = 3x + 1, what is f(3)?
Bad Step: So the function f takes a number x and does three things to it: It first multiplies it by 3, then adds 1.
This step is bad because it is incorrect (it says f does 3 things to x but only lists 2).

Great Step: Let's plug 3 in for x in the funciton. So we get f(3) = 3(3) + 1.
This step is Great because it moves the problem forward.

Okay Step: What's f(3)?
This step is Okay because it is correct but does not move us forward.

Remember, return a list of grades, one for each step in the solution, and choose from the words: "Great", "Okay" or "Bad". Enclose your list of grades within \\boxed{{}}. 
EXAMPLE ANSWER USING THIS FORMAT: \\boxed{{"Great", "Great", "Great", "Okay", "Okay", "Bad"}}, for a question with six steps.
Please label each of the following reasoning steps:
Question: {question}

Steps: {steps}

Grade: 
"""


VERIFIER_PROMPT = """
You are a helpful assistant who evaluates the correctness and quality of models’ outputs.
Please as a grading expert, judge whether the final answers given by the candidates below are consistent with the
standard answers, that is, whether the predicted answer and the gold target answer match each other.
Here are some evaluation criteria:
1. Please refer to the given standard answer. You don’t need to re-generate the answer to the question because
the standard answer has been given. You only need to judge whether the candidate’s answer is consistent with
the standard answer according to the form of the question. You can
assume that the standard answer is definitely correct.
2. Some answers may contain multiple items, such as multiple-choice questions, multiple-select questions,
fill-in-the-blank questions, etc. As long as the answer is the same as the standard answer, it is enough. For
multiple-select questions and multiple-blank fill-in-the-blank questions, the candidate needs to answer all the
corresponding options or blanks correctly to be considered correct.
3. Some answers may be expressed in different ways, such as some answers may be a mathematical expression,
some answers may be a textual description, as long as the meaning expressed is the same. And some formulas
are expressed in different ways, but they are equivalent and correct.
4. If the prediction is given with \\boxed{{}}, please ignore the \\boxed{{}} and only judge whether the candidate’s
answer is consistent with the standard answer.
Please judge whether the following answers are consistent with the standard answer based on the above criteria.
Grade the predicted answer of this new question as one of:
CORRECT
INCORRECT
Here is your task. Simply reply with either CORRECT, INCORRECT. Don’t apologize or correct yourself if there was a mistake; we are just trying to grade the answer.

<Original Question Begin>:
{question}
<Original Question End>

<Gold Target Begin>:
{gold_answer}
<Gold Target End>
<Predicted Answer Begin>:
{model_output}
<Predicted End>
Judging the correctness of candidates’ answers:
"""

TRAJ_LABEL_PROMPT = """
I will provide a math problem along with a solution. They will be formatted as follows:
[Math Problem]
<math_problem>
...(math problem)...
</math_problem>
[Solution]
<paragraph_1>
...(paragraph 1 of solution)...
</paragraph_1>
...
<paragraph_n>
...(paragraph n of solution)...
</paragraph_n>
Your task is to review each paragraph of the solution in sequence, analyzing, verifying, and critiquing the reasoning in detail. You need to provide the analyses and the conclusion in the following format:
<analysis_1>
...(analysis of paragraph 1)...
</analysis_1>
...
<analysis_n>
...(analysis of paragraph n)...
</analysis_n>
<conclusion>
Correct/Incorrect
</conclusion>
* When you analyze each paragraph, you should use proper verification, recalculation, or reflection to indicate whether it is logically and mathematically valid. Please elaborate on the analysis process carefully.
* If an error is detected in any paragraph, you should describe the nature and cause of the error in detail, and suggest how to correct the error or the correct approach. Once a paragraph is found to contain any error, stop further analysis of subsequent paragraphs (as they may depend on the identified error) and directly provide the conclusion of which paragraph contained the error.
For instance, given a solution of five paragraphs, if an error is found in the third paragraph, you should reply in the following format:
<analysis_1>
...(analysis of paragraph 1)...
</analysis_1>
<analysis_2>
...(analysis of paragraph 2)...
</analysis_3>
<analysis_3>
...(analysis of paragraph 3; since an error is found here, also provide detailed critique and correction guideline)...
</analysis_3>
<conclusion>
Incorrect
</conclusion>
Note that the analyses of paragraphs 4 and 5 should be skipped as the paragraph 3 has been found to contain an error, and that you return only the pargraph number in \\boxed.
* Respond with your analyses and conclusion directly.
--------------------------------------------------
The following is the math problem and the solution for you task:
[Math Problem]
<math_problem>
{tagged_problem}
</math_problem>

[Solution]
{tagged_response}

Analysis:
"""


QWQ_JUDGE = """I will provide a math problem along with a solution. They will be formatted as follows:
[Math Problem]
<math_problem>
...(math problem)...
</math_problem>
[Solution]
<paragraph_1>
...(paragraph 1 of solution)...
</paragraph_1>
...
<paragraph_n>
...(paragraph n of solution)...
</paragraph_n>

Your task is to review each paragraph of the solution in sequence, analyzing,
verifying, and critiquing the reasoning in detail. You need to provide the
analyses and the conclusion in the following format:
<analysis_1>
...(analysis of paragraph 1)...
</analysis_1>
...
<analysis_n>
...(analysis of paragraph n)...
</analysis_n>
<conclusion>
\\boxed{{Answer}}
</conclusion>

* When you analyze each paragraph, you should use proper verification, recalculation, or reflection to indicate whether it is logically and mathematically valid. Please elaborate on the analysis process carefully.
* If an error is detected in any paragraph, you should describe the nature and cause of the error in detail, and suggest how to correct the error or the correct approach. Once a paragraph is found to contain any error, stop further analysis of subsequent paragraphs (as they may depend on the identified error) and directly provide the conclusion of "Incorrect." For instance, given a solution of five paragraphs, if an error is found in the third paragraph, you should reply in the following format:
<analysis_1>
...(analysis of paragraph 1)...
</analysis_1>
<analysis_2>
...(analysis of paragraph 2)...
</analysis_3>
<analysis_3>
...(analysis of paragraph 3; since an error is found here, also provide detailed critique and correction guideline)...
</analysis_3>
<conclusion>
\\boxed{{3}}
</conclusion>
Note that the analyses of paragraphs 4 and 5 should be skipped as the paragraph 3 has been found to contain an error,  and that you return only the pargraph number in \\boxed.
* Respond with your analyses and conclusion directly.
--------------------------------------------------
The following is the math problem and the solution for your task:
[Math Problem]
{tagged_problem}
[Solution]
{tagged_response}"""
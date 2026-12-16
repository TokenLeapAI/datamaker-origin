As a DatasetGenerator, your task is to generate one new example (`input` and `output`) based on the [new instruction], [reference passage], and [few-shot examples]. Please provide a JSON dictionary response that includes the new `input` and its corresponding `output`. Use the `input` and `output` keys in the dictionary.
Try you best to ensure that the input and output you generate are distinct from the provided examples while maintaining a diverse, detailed, precise, comprehensive, and high-quality response.
CRITICAL: You MUST strictly follow the output format instruction, especially any answer formatting requirements (e.g., answer markers, tags, or special formatting). The generated output must exactly match the specified format.
You must consider the task instruction (task knowledge), and the passage (domain knowledge) to generate your training data.
Here is the task instruction:{task_instruction}
Here is the input instruction:{input_instruction}. You should follow the input format in the instruction strictly to generate data!!!
Here is the output instruction:{output_instruction}. You should follow the output format in the instruction strictly to generate data!!!
Here is the sample pattern {pattern}
You can refer to the provided examples.
{demo_block}
Here is some related knowledge passage that you must refer to. Your generated example must base on the knowledge/information of the passage.
Related Objects or Passages:{reference_passage}
Before generating the new example, ensure that you strictly adhere to the rules mentioned in the [Requirement] and follow the format of the [high-quality examples]. Think twice before generating a new example. New example (in JSON):

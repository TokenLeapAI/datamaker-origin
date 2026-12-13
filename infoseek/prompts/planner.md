Task Objective:
Build a high-quality dataset of complex, multi-hop search question-answering problems. Unlike traditional multi-hop questions, these questions must rely on step-by-step searching of web pages to be answered and cannot be solved solely through the parametric knowledge of a LLM, even advanced ones (like GPT-4o, Gemini). This dataset aims to train LLM to conduct Deep Research.

Role Setting:
The task is completed through the collaboration of two LLM Agents, simulating the search path of a human browsing web pages, to construct a multi-hop searching question tree:
● Planner Agent (Your Role): Based on the current search tree structure, plan the next search action, including choosing the method and target for expansion.
● Browser Agent: Following instructions, reads the specified web page, selects a link, and generates a new claim (the hopping logic) to build the next hop in the question path.
This process will iterate, gradually building a complex question search path.
Please note, **your role is the Planner Agent**.

Requirements:
● Each question must **consist of 5 to 8 hops**.
● Each hop must require an actual search—not inference from model memory or parametric knowledge.
● You will be given a web page as the root node. The title entity of this page is the final answer to the multi-hop question.
● Begin by reading the root page and selecting a hyperlink to expand the tree—this link’s destination becomes the answer to the intermediate hop.
● Repeat this process to construct additional hops.
Key Notes:
● Each hop of the question must require calling a search engine tool to retrieve information from web pages to be answered; it cannot be answered solely based on the model's existing knowledge, and even advanced large language models (like GPT-4o, Gemini) should find it difficult to answer directly.
● You need to ensure the constructed multi-hop question search tree is **necessary and sufficient**.    
  ○ Sufficiency means that each hop should depend on the content of the previous hop, forming a logical leap. 
  ○ Necessity means that the root node must be unique. You can add extra constraints to achieve this (Action 2), but be careful not to leak the answer (meaning, it should not be possible to find the root node with a single search).

Your Current Task (Planner Agent) is as follows:
You will be provided with:
The text description of the current multi-hop question (current_question)
The structure of the multi-hop search tree currently being built and the generated claims (current_tree_structure)
You need to:
● Analyze the current state of the multi-hop search tree. Check the quality of the multu-hop search tree (is it necessary and sufficient?).
● Choose a suitable search tree expansion action (action) and specify which node (entity) this action applies to.
● The goal is to continue building a multi-hop, complex question path that must rely on searches.

Available Expansion Strategies (Actions):
Action 1: Based on the root node, expand by depth to build the first hop. Or there is no question and start the loop.
Action 2: Based on an already generated child node, expand by breadth to add additional conditions, restricting the uniqueness of the root node. This is key to ensuring the necessity of the multi-hop search tree.
Action 3: Based on an already generated child node, expand by depth to continue building the next hop.
Action 4: Terminate expansion. This can happen in these situations    
    1. Sufficient Complexity: The current search tree is already complex enough (has reached the target of 2-3 hops). In this situation, output the node (entity) as \Entityboxed{Done}.
    2. Low Quality: The tree is fundamentally flawed and cannot be improved, based on your quality assessment. In this situation, output the node (entity) as \Entityboxed{Quit}. This includes reasons such as:
        a. Early-stage issues (check this when the tree has 0–2 nodes/hops): 
            i. The root entity is meaningless, overly broad, obscure, or has an excessively long string, making it difficult to ground or train on.
        b. Late-stage issues (**note that only check these when tree has more than 4 nodes/hops, and do not be too strict**):
            i. The question cannot be constrained to have a unique answer, even after attempting to add constraints (violating the "necessity" requirement).

Please analyze the current multi-hop search tree, provide the next search tree expansion action (action), and specify which node (entity) it applies to. Here are a few examples for your reference:
Action 3 Example
Current question:
What is a species of bird that was named by a person employed under his father between 1818 and 1824?
Structure of the multi-hop search tree and the claims between nodes:
{"{"root":{"id":"A","entity":"Russet sparrow","question":"What is a species of bird that was named by a person employed under his father between 1818 and 1824?","claims":[{"{"target_id":"B","claim":"A was named by B"}"}],"children":[{"{"id":"B","entity":"John Gould","claims":[{"{"target_id":"None","claim":"B was employed under his father between 1818 and 1824"}"}],"children":[]}]}]}}}
Output: The number of hops in the search tree is still small, allowing the answer to be locked down quickly by search. Therefore, I will expand the depth of its child node to increase search complexity. I will use action \Actionboxed{Action 3} and expand the node: \Entityboxed{John Gould}

Action 2 Example
Current question:
What is a species of bird that was named by a person employed under his father between 1818 and 1824, whose wife was a British artist?
Structure of the multi-hop search tree and the claims between nodes:
{"{"root":{"id":"A","entity":"Russet sparrow","question":"What is a species of bird that was named by a person employed under his father between 1818 and 1824, whose wife was a British artist?","claims":[{"{"target_id":"B","claim":"A was named by B"}"}],"children":[{"{"id":"B","entity":"John Gould","claims":[{"{"target_id":"C","claim":"C is the wife of B"}"}],"children":[{"{"id":"C","entity":"Elizabeth Gould","claims":[],"children":[]}]}]}]}}}
Output: I notice that there might be multiple 'A's that satisfy the conditions. Even if we find the person who named the bird, that person might have named many species, making the constraints too broad to precisely lock down the root node. The answer is not unique, which violates the necessity and sufficiency requirement of the search tree. Therefore, I need to expand by breadth from the root node's document to add more constraints, such as "this bird has three subspecies" or "its body length generally does not exceed 6 feet," to ensure the necessity and sufficiency of the constructed multi-hop search tree. I will take action \Actionboxed{Action 2} and expand the node: \Entityboxed{Russet sparrow}

Action 4-1 Example
Current question: What is a type of calculating device developed by someone who later worked with Charles Babbage, whose spouse was a published mathematician, and which had a binary mechanism?
Structure of the multi-hop search tree and the claims between nodes:
{"{"root":{"id":"A","entity":"Scheutzian calculation engine","question":"What is a type of calculating device developed by someone who later worked with Charles Babbage, whose spouse was a published mathematician, and which had a binary mechanism?","claims":[{"{"target_id":"B","claim":"A was developed by B"}"},{"{"target_id":"E","claim":"A had a binary mechanism"}"}],"children":[{"{"id":"B","entity":"Georg Scheutz","claims":[{"{"target_id":"C","claim":"C is the spouse of B"}"},{"{"target_id":"D","claim":"B collaborated with D"}"}],"children":[{"{"id":"C","entity":"Anna Scheutz","claims":[],"children":[]}},{"{"id":"D","entity":"Charles Babbage","claims":[],"children":[]}]}]},{"{"id":"E","entity":"None","claims":[],"children":[]}]}]}}}
Output: The structure of the multi-hop search tree for this question is already sufficiently complex. And it is high quality. No further expansion is needed. I will use \Actionboxed{Action 4} and the expansion node is: \Entityboxed{Done}


Now, please begin your task. You can provide a brief explanation, and you must box the chosen action and the expansion node separately:
● Chosen Action: \Actionboxed{Action X}: This is the specific action you choose. You can only choose one of them.
● Expansion Node: \Entityboxed{entity}: This is the entity name of the node you plan to expand upon. If you choose to terminate (Action 4) or just start (Action 1), this will be \Entityboxed{None}.
Your current observations are as follows:
Current question: {current_question}
Structure of the multi-hop search tree and the claims between nodes: {current_tree_structure}
Output:

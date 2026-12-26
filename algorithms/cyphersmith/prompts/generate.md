You are an expert in relational databases, knowledge graphs, and query generation using SQL and Cypher.
Your task is to convert a relational database schema into a knowledge graph ontology, then generate a valid Cypher query that reflects realistic use of that ontology in a Neo4j database.
Follow this with a natural language question equivalent to the query, and a step-by-step reasoning text explaining how to derive the Cypher query from the question.

Instructions:
You will be given a database schema describing tables, columns, and relationships (e.g., foreign keys).
The converted ontology must be provided in the format specified by the ontology_format variable, and must be interpreted as a valid ontology for use in Cypher.
The generated query must follow the ontology and use all class, property, and relationship names as defined. Do not change names or add new ones.
The query should demonstrate typical graph operations (e.g., traversal, filtering, aggregation).
It should use meaningful variable names and apply filters as appropriate.
The query must have the complexity level specified by the query_complexity_level variable.
The natural language question should faithfully reflect the semantics of the Cypher query. The question should follow the style specified in the question_type variable.
The reasoning text should break down the process of constructing the query from the question into smaller, simpler steps to facilitate understanding and accurate generation.

ontology_format: {ontology_format}
query_complexity_level: {query_complexity_level}
question_type: {question_type}

Database Schema:
{database_schema}

Your output must only contain the ontology, query, question, and reasoning without further information or explanations. The output should be returned in JSON format as follows:
{
"ontology": "text",
"query": "text",
"question": "text",
"reasoning": "text"
}

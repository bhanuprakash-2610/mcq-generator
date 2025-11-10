import os   
import json 
import traceback
import pandas as pd
from dotenv import load_dotenv
from src.mcq_generator.utils import read_file, get_table_data
from src.mcq_generator.logger import logging
#imporing necessary packages packages from langchain from
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain,SequentialChain

load_dotenv()

key=os.getenv("HUGGINGFACE_TOKEN")

template="""
Text: {text}
You are an expert MCQ maker. Given the above text, it is your job to \
create a quiz of {number} multiple choice questions for {subject} students in {tone} tone.
Make sure the questions are not repeated and check all the questions to be confirming the text as well.
Make sure to format your response like RESPONSE_JSON below and use it as a guide. \
Ensure to make {number} MCQs
### RESPONSE_JSON 
{response_json}
"""

template2="""
You are an expert english grammarian and writer. Given a Multiple Choice Quiz for {subject} students.\ 
You need to evaluate the complexity of the question and give a complete analysis of the quiz. Only use at max 50 words for the complexity.
if the quiz is not at per with the cognitive and analytical abilities of the students, \ 
update the quiz questions which needs to be changed and change the tohe such that it perfectly fits the student
Quiz MCQs:
{quiz}
Check from an expert English Writer of the above quiz:
"""

# llm= ChatOpenAI(openai_api_key=key,model_name="gpt-3.5-turbo", temperature=0.3)
model = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    do_sample=False,
    temperature=0.3,
    huggingfacehub_api_token=key
)

chat = ChatHuggingFace(llm=model, verbose=True)

quiz_generation_prompt = PromptTemplate(
input_variables=["text", "number", "grade", "tone", "response_json"], template=template)

quiz_chain=LLMChain(llm=chat, prompt=quiz_generation_prompt, output_key="quiz", verbose=True)

quiz_evaluation_prompt=PromptTemplate(input_variables=["subject", "quiz"], template=template2)
review_chain=LLMChain(llm=chat, prompt=quiz_evaluation_prompt, output_key="review", verbose=True)
# This is an Overall Chain where we run the two chains in Sequence
generate_evaluate_chain=SequentialChain(chains=[quiz_chain, review_chain], input_variables=["text", "number","subject","tone", "response_json"],
output_variables=["quiz", "review"], verbose=True)


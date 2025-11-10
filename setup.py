from setuptools import find_packages, setup

setup(
    name='mcq-generator',
    version='0.0.1',
    author='bhanuprakash',
    author_email='gundubilli.bp@gmail.com',
    install_requires=["langchain_huggingface", "langchain", "streamlit", "python-dotenv", "PyPDF2"], 
    packages=find_packages()
)
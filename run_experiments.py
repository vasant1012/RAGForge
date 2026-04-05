from src.pipeline import RAGPipeline
# from src.evaluation import evaluate_pipeline
from src.logger import logger
import json

# Load dataset
with open("data/eval_set.json", "r") as f:
    dataset = json.load(f)

pipeline = RAGPipeline()
# pipeline.build("data/sample_docs.txt")
pipeline.build("data/ML_doc.pdf")

# results = evaluate_pipeline(pipeline, dataset)
for i in range(len(dataset)):
    question = dataset[i]["question"]
    logger.info(f"Question: {question}")
    answer, context = pipeline.query(question)
    logger.info(f"Answer: {answer}")

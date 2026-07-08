from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
    from ragas import evaluate
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}
    
     # Validate inputs 
    if not question or not question.strip():
        return {"error": "Question is empty — nothing to evaluate"}
    if not answer or not answer.strip():
        return {"error": "Answer is empty — nothing to evaluate"}
    if not contexts or not any(c and c.strip() for c in contexts):
        return {"error": "No retrieved contexts — cannot evaluate grounding"}

    try:
        # TODO: Create evaluator LLM with model gpt-3.5-turbo
        evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo"))
        # TODO: Create evaluator_embeddings with model test-embedding-3-small
        evaluator_embeddings = LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(model="text-embedding-3-small")
        )

        # TODO: Define an instance for each metric to evaluate
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )

        # TODO: Evaluate the response using the metrics
        metrics = {
            "response_relevancy": ResponseRelevancy(
                llm=evaluator_llm, embeddings=evaluator_embeddings
            ),
            "faithfulness": Faithfulness(llm=evaluator_llm),
        }

        scores = {}
        for name, metric in metrics.items():
            try:
                scores[name] = float(metric.single_turn_score(sample))
            except Exception as e:
                scores[name] = 0.0
                scores[f"{name}_error"] = str(e)[:100]

        # TODO: Return the evaluation results
        return scores

    except Exception as e:
        return {"error": f"Evaluation failed: {str(e)}"}

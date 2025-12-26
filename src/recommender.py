from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(
            api_key=api_key,
            model=model_name,
            temperature=0
        )

        prompt = get_anime_prompt()

        self.chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
        )

    def get_recommendation(self, query: str):
        response = self.chain.invoke(query)
        return response.content

















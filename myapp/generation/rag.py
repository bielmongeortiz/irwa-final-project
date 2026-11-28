import os
from groq import Groq
from dotenv import load_dotenv

from myapp.search.preprocessing import BOOLEAN_DETAIL_KEYS, DETAIL_KEYS
load_dotenv()  # take environment variables from .env


class RAGGenerator:
    """Baseline RAG: the LLM only receives the pid and title of each retrieved product."""

    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    def format_product(self, res) -> str:
        """One line of the prompt for a retrieved product."""
        return f"- PID: {res.pid}, Title: {res.title}"

    def build_prompt(self, user_query: str, retrieved_results: list, info: dict = None, top_N: int = 20) -> str:
        """Fill the prompt template with the query and the first top_N products (info is not used by the baseline)."""
        formatted_results = "\n".join([self.format_product(res) for res in retrieved_results[:top_N]])
        return self.PROMPT_TEMPLATE.format(retrieved_results=formatted_results, user_query=user_query)

    def generate_response(self, user_query: str, retrieved_results: list, info: dict = None, top_N: int = 20) -> str:
        """
        Generate a response using the retrieved search results.

        :param user_query: the text written by the user
        :param retrieved_results: the ranked ResultItem list returned by the search engine
        :param info: the info dictionary returned by the search engine (partial match, matched and unknown words)
        :param top_N: number of products sent to the LLM
        :return: the generated suggestion, or a default message if the API fails
        """
        DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."
        try:
            client = Groq(
                api_key=os.environ.get("GROQ_API_KEY"),
            )
            model_name = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

            prompt = self.build_prompt(user_query, retrieved_results, info, top_N)

            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=model_name,
            )

            generation = chat_completion.choices[0].message.content
            return generation
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER


class ImprovedRAGGenerator(RAGGenerator):
    """
    RAG with two improvements over the baseline:
    1. Product metadata: each product is sent with its brand, sub-category, price, discount, rating, stock
       and the descriptive product_details of Part 1, so the LLM can compare products on real values.
    2. Partial matches: the LLM is told when no product contains all the words of the query and which words
       are unknown, and when nothing fits it explains why and suggests the closest product or a new search.
    The rest of the prompt is the baseline one, so the differences come only from these two changes.
    """

    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, say so in one sentence, explain which part of the request the retrieved
        products do not cover, and suggest the closest product (with its PID) or how to rephrase the search.

        ## Search Information:
        {search_info}

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    def format_product(self, res) -> str:
        """One line per product with the metadata a shopper compares: brand, price, rating, stock and details."""
        parts = [f"PID: {res.pid}", f"Title: {res.title}"]
        if res.brand:
            parts.append(f"Brand: {res.brand}")
        if res.sub_category:
            parts.append(f"Sub-category: {res.sub_category}")
        if res.selling_price is not None:
            price = f"Price: ₹{res.selling_price:,.0f}"
            if res.actual_price and res.actual_price > res.selling_price:
                price += f" (was ₹{res.actual_price:,.0f}"
                price += f", {res.discount:.0f}% off)" if res.discount is not None else ")"
            parts.append(price)
        rating = f"{res.average_rating}/5" if res.average_rating is not None else "no rating"
        parts.append(f"Rating: {rating}")
        parts.append("Out of stock" if res.out_of_stock else "In stock")
        # the same descriptive product_details that are indexed in Part 1
        details = res.product_details or {}
        values = [f"{key}: {details[key]}" for key in DETAIL_KEYS if details.get(key)]
        values += [key for key in BOOLEAN_DETAIL_KEYS if str(details.get(key, "")).lower() == "yes"]
        if values:
            parts.append("Details: " + "; ".join(values))
        return "- " + " | ".join(parts)

    def build_prompt(self, user_query: str, retrieved_results: list, info: dict = None, top_N: int = 20) -> str:
        formatted_results = "\n".join([self.format_product(res) for res in retrieved_results[:top_N]])
        return self.PROMPT_TEMPLATE.format(search_info=self.search_info(info), retrieved_results=formatted_results,
                                           user_query=user_query)

    @staticmethod
    def search_info(info: dict = None) -> str:
        """Explain to the LLM how well the retrieved products match the words of the query."""
        if not info or not info.get("partial"):
            return "Every retrieved product contains all the words of the request."
        text = (f"No product contains all the words of the request. The retrieved products contain only "
                f"{info['matched']} of the {info['words']} search words, so they may not fit the request.")
        if info.get("ignored"):
            text += " Words that do not appear in the catalogue: " + ", ".join(info["ignored"]) + "."
        return text

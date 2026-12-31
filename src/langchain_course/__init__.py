import os

from httpx import ConnectError
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    model_name = os.getenv("OLLAMA_MODEL") or "llama3.2:latest"
    print(f"Summarizing with {model_name}...", flush=True)

    information = """Elon Reeve Musk (/ˈiːlɒn/ ⓘ EE-lon; born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $858.9 billion.

Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal.

In 2002, Musk became an American citizen and founded SpaceX, a space technology company, also becoming its CEO and chief engineer. Musk joined Tesla as an angel investor in 2004 and became its CEO and product architect in 2008. In 2015, Musk co-founded OpenAI to advance artificial intelligence (AI) research, but later left; his growing discontent with the organization's direction and leadership in the 2020s AI boom led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired the social media company Twitter and made significant changes, including re-establishing it as X Corp. and rebranding its social networking service as X in 2023. His other businesses include Neuralink, a neurotechnology company that he co-founded in 2016, and the Boring Company, a tunneling company that he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if certain milestones are met, such as achieving a market capitalization of $8.5 trillion. Musk became the first US-dollar trillionaire upon the initial public offering of SpaceX in June 2026, though a SpaceX stock collapse brought him under the threshold by the next month.

Musk was the largest donor in the 2024 United States presidential election, in which he supported Republican nominee Donald Trump. After Trump's inauguration in January 2025, Musk served as a Senior Advisor to President Trump and the de facto head of the Department of Government Efficiency (DOGE). Musk left the Trump administration in May 2025 and returned to managing his companies; shortly thereafter he had a public feud with Trump. Musk also became the largest political donor in American history when he supported Republican nominees in the 2026 midterm elections.

Musk is a supporter of global far-right politics, figures, and political parties. His political activities, statements and views have made him a polarizing figure. He has been criticized for making unscientific, false and misleading statements, promoting conspiracy theories, and affirming antisemitic, white nationalist and transphobic comments. His acquisition of Twitter was controversial because, following his pledge to decrease censorship, there was an increase in hate speech and misinformation on the service. His role in the second Trump administration attracted public backlash, particularly in response to DOGE and its cuts to the US Agency for International Development (USAID), which epidemiological modeling estimated had led to hundreds of thousands of deaths."""

    prompt = PromptTemplate.from_template(
        "Use only the biography below. Do not add details or infer motives. "
        "Write a two-sentence summary followed by exactly two numbered facts. "
        "For each fact, quote one short sentence directly from the biography.\n\n"
        "Biography:\n{information}"
    )
    # Use the CPU because CUDA crashes during model warm-up on this machine.
    model = ChatOllama(
        model=model_name,
        temperature=0,
        num_gpu=0,
    )
    chain = (prompt | model).with_config(run_name="Biography Summary")

    try:
        response = chain.invoke({"information": information})
    except (ConnectionError, ConnectError):
        raise SystemExit(
            "Cannot connect to Ollama. Start the Ollama app or run 'ollama serve'. "
            "If using a remote server, check OLLAMA_HOST."
        ) from None
    print(response.content)


if __name__ == "__main__":
    main()

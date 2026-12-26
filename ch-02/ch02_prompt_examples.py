import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts.few_shot import FewShotPromptTemplate
# from pathlib import Path


# BASE_DIR = Path(__file__).resolve().parent.parent
# load_dotenv(BASE_DIR / ".env")

load_dotenv()

API_KEY = os.getenv("AVALAI_API_KEY", "")
MODEL = os.getenv("AVALAI_MODEL", "")
BASE_URL = "https://api.avalai.ir/v1"

if not API_KEY:
    raise ValueError(
        "AVALAI_API_KEY was not found. Check that your .env file "
        "is in the project root and contains AVALAI_API_KEY."
    )

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

# ---------------------------------------------------------------------
# 2. Direct call to the chat completions API
# ---------------------------------------------------------------------

def example_direct_api():

    prompt_input = """
        Write a concise message to remind users to be vigilant
        about phishing attacks.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt_input},
        ],
    )

    print(response.choices[0].message.content)


# ---------------------------------------------------------------------
# 3. Call the model through LangChain
# ---------------------------------------------------------------------

# LangChain can use the same AvalAI endpoint through ChatOpenAI.

llm = ChatOpenAI(
    api_key=API_KEY, # type: ignore
    base_url=BASE_URL,
    model=MODEL,
)

def example_langchain_invoke():
    print("\n" + "=" * 70)
    print("EXAMPLE 2 - LangChain invoke")
    print("=" * 70)

    prompt_input = (
        "Write a concise message to remind users to be vigilant "
        "about phishing attacks."
    )

    response = llm.invoke(prompt_input)
    print(response.content)


# ---------------------------------------------------------------------
# 4. Create a prompt dynamically using a Python function
# ---------------------------------------------------------------------

def generate_text_summary_prompt(text, num_words, tone):
    return (
        "You are an experienced copywriter. "
        f"Write a summary of approximately {num_words} words "
        f"of the following text, using a {tone} tone:\n\n{text}"
    )


segovia_aqueduct_text = """
The Aqueduct of Segovia (Spanish: Acueducto de Segovia) is a Roman
aqueduct in Segovia, Spain. It was built around the first century AD
to channel water from springs in the mountains 17 kilometres (11 mi)
away to the city's fountains, public baths and private houses, and was
in use until 1973.

Its elevated section, with its complete arcade of 167 arches, is one
of the best-preserved Roman aqueduct bridges and the foremost symbol
of Segovia, as evidenced by its presence on the city's coat of arms.
The Old Town of Segovia and the aqueduct were declared a UNESCO World
Heritage Site in 1985.

As the aqueduct lacks a legible inscription, the date of construction
cannot be definitively determined. The general date of construction
was long a mystery, although it was thought to have been during the
1st century AD, during the reigns of the Emperors Domitian, Nerva,
and Trajan. At the end of the 20th century, Géza Alföldy deciphered
the text on the dedication plaque by studying the anchors that held
the now missing bronze letters in place. He determined that Emperor
Domitian (AD 81–96) ordered its construction, and the year 98 AD was
proposed as the most likely date of completion.

However, in 2016 archaeological evidence was published which points
to a slightly later date, after 112 AD, during the government of
Trajan or in the beginning of the government of Emperor Hadrian,
from 117 AD.
"""


def example_dynamic_prompt():
    print("\n" + "=" * 70)
    print("EXAMPLE 3 - Building a prompt with a Python function")
    print("=" * 70)

    input_prompt = generate_text_summary_prompt(
        text=segovia_aqueduct_text,
        num_words=20,
        tone="knowledgeable and engaging",
    )

    response = llm.invoke(input_prompt)
    print(response.content)


# ---------------------------------------------------------------------
# 5. Use LangChain PromptTemplate
# ---------------------------------------------------------------------

def example_prompt_template():
    print("\n" + "=" * 70)
    print("EXAMPLE 4 - LangChain PromptTemplate")
    print("=" * 70)

    prompt_template = PromptTemplate.from_template(
        """You are an experienced copywriter.
Write a summary of approximately {num_words} words of the following
text, using a {tone} tone:

{text}"""
    )

    prompt = prompt_template.format(
        text=segovia_aqueduct_text,
        num_words=20,
        tone="knowledgeable and engaging",
    )

    response = llm.invoke(prompt)
    print(response.content)


# ---------------------------------------------------------------------
# 6. Basic classification prompt
# ---------------------------------------------------------------------

def example_classification():
    print("\n" + "=" * 70)
    print("EXAMPLE 5 - Classification without Few-Shot PromptTemplate")
    print("=" * 70)

    prompt_input = """
Classify the following numbers as Abra, Kadabra or Abra Kadabra:

3, 4, 5, 7, 8, 10, 11, 13, 35

Examples:
6  // not divisible by 5, not divisible by 7 // None
15 // divisible by 5, not divisible by 7     // Abra
12 // not divisible by 5, not divisible by 7 // None
21 // not divisible by 5, divisible by 7     // Kadabra
70 // divisible by 5, divisible by 7         // Abra Kadabra

For each input number, provide the number, a short reason, and its
classification.
"""

    response = llm.invoke(prompt_input)
    print(response.content)


# ---------------------------------------------------------------------
# 7. Few-Shot Prompting
# ---------------------------------------------------------------------

def example_few_shot_prompt():
    print("\n" + "=" * 70)
    print("EXAMPLE 6 - Few-Shot PromptTemplate")
    print("=" * 70)

    examples = [
        {
            "number": 6,
            "reasoning": "not divisible by 5 nor by 7",
            "result": "None",
        },
        {
            "number": 15,
            "reasoning": "divisible by 5 but not by 7",
            "result": "Abra",
        },
        {
            "number": 12,
            "reasoning": "not divisible by 5 nor by 7",
            "result": "None",
        },
        {
            "number": 21,
            "reasoning": "divisible by 7 but not by 5",
            "result": "Kadabra",
        },
        {
            "number": 70,
            "reasoning": "divisible by 5 and by 7",
            "result": "Abra Kadabra",
        },
    ]

    example_prompt = PromptTemplate(
        input_variables=["number", "reasoning", "result"],
        template="{number} // {reasoning} // {result}",
    )

    few_shot_prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        suffix=(
            "Classify the following numbers as Abra, Kadabra or "
            "Abra Kadabra:\n{comma_delimited_input_numbers}"
        ),
        input_variables=["comma_delimited_input_numbers"],
    )

    prompt_input = few_shot_prompt.format(
        comma_delimited_input_numbers="3, 4, 5, 7, 8, 10, 11, 13, 35"
    )

    response = llm.invoke(prompt_input)
    print(response.content)


# ---------------------------------------------------------------------
# 8. Run the examples
# ---------------------------------------------------------------------

if __name__ == "__main__":
    
    print(f"Connected configuration: AvalAI | Model: {MODEL}")

    example_direct_api()
    # example_langchain_invoke()
    # example_dynamic_prompt()
    # example_prompt_template()
    # example_classification()
    # example_few_shot_prompt()

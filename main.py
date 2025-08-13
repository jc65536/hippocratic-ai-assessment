import os
from openai import OpenAI
from openai.types.responses import Response
from dataclasses import dataclass

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL = "gpt-3.5-turbo"

instructions = """
Use simple language that a 5 to 10 year old child can understand!!
"""

"""
Before submitting the assignment, describe here in a few sentences what you
would have built next if you spent 2 more hours on this project:

Although GPT is great at expanding on snippets of the story, it tends to
summarize the story at the end of every snippet. For example, with the default
prompt, it tends to emphasize Alice and Bob's friendship after every single
segment, which gets repetitive. I tried to get GPT to concatenate the story with
sensible transitions, but it always summarized the story, dropping tons of
details and returning only a dry summary that would definitely put any child to
sleep.

I would also spend more time on getting the resolution to flow better with the
rest of the story. Right now, it sounds more like a summary of the story.
"""


example_requests = [
    "A story about a girl named Alice and her best friend Bob, who happens to be a cat.",
]


def setup_context() -> Response:
    return client.responses.create(
        model=MODEL,
        input="""
You are a creative storyteller telling a bedtime story to a 5 to 10 year old
child. Your goal is to tell an engaging and relaxing bedtime story with a
beginning, complications, climax, and resolution. Use language that a 5 to 10
year old child would be familiar with. Don't output anything, await further
instructions.
"""
    )


@dataclass
class StoryInfo:
    characters: list[str]
    setting: str
    plot: list[str]
    mood: str | None


@dataclass
class Outline:
    characterization: dict[str, str]
    setting: str
    complications: str
    climax: str
    resolution: str


def parse_input(prev: Response, input: str) -> tuple[Response, StoryInfo]:
    response = client.responses.create(
        model=MODEL,
        previous_response_id=prev.id,
        input=[
            {
                "role": "user",
                "content": """
                A 5 to 10 year old child asked to hear a bedtime story about the
                following:
                """,
            },
            {"role": "user", "content": input},
            {
                "role": "user",
                "content": """
                Identify the characters or subjects in the story prompt and
                output as a comma separated list, or say 'None' if no characters
                are specified.
                """
            }
        ],
    )

    match response.output_text:
        case "None":
            characters = None
        case s:
            characters = [c.strip() for c in s.split(",")] or None

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input="""
        Identify the setting (which could include location and time period) in
        the story prompt, or say 'None' if no setting is specified
        """,
    )

    match response.output_text:
        case "None":
            setting = None
        case s:
            setting = s

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input="""
        Identify the plot elements in the story prompt and output as a comma
        separated list, or say 'None' if no plot elements are specified.
        """,
    )

    match response.output_text:
        case "None":
            plot = None
        case s:
            plot = [c.strip() for c in s.split()] or None

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input="""
        Identify the story's mood from the story prompt, or say 'None' if no
        mood is specified.
        """,
    )

    match response.output_text:
        case "None":
            mood = None
        case s:
            mood = s

    if characters is None:
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input="""
            The child did not specify any characters. Based on the other parts
            of the prompt, think of some suitable characters for the story.
            Output as a comma separated list.
            """,
            instructions=instructions,
        )

        characters = [c.strip() for c in response.output_text.split(",")]

    if setting is None:
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input="""
            The child did not specify the setting. Based on the other parts of
            the prompt, think of a suitable setting for the story.
            """,
            instructions=instructions,
        )

        setting = response.output_text

    if plot is None:
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input="""
            The child did not specify any plot elements. Based on the other
            parts of the prompt, think of some suitable plot elements for the
            story. Each plot element should be a brief phrase. Output as a comma
            separated list.
            """,
            instructions=instructions,
        )

        plot = [c.strip() for c in response.output_text.split(",")]

    return response, StoryInfo(characters, setting, plot, mood)


def draft_outline(prev: Response, info: StoryInfo) -> tuple[Response, Outline]:
    response = client.responses.create(
        model=MODEL,
        previous_response_id=prev.id,
        input="""
        Now, you will give a brief outline of the bedtime story you will tell.
        Keep the scope of the story small, so that the finished story is not too
        long for a bedtime story. Do not give the outline yet, await further
        instructions
        """
    )

    characterization: dict[str, str] = {}

    for char in info.characters:
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input=[
                {"role": "user", "content": f"Tell me more about this character no more than 3 sentences: {char}"},
                {"role": "user", "content": """
                Some ideas to brainstorm from most important to least important:
                role in the story, relationship to other characters, appearance,
                personality, and abilities
                """},
            ],
            instructions=instructions,
        )

        characterization[char] = response.output_text

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input="""
        Tell me more about the setting in a few sentences.
        """,
        instructions=instructions,
    )

    setting = response.output_text

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=[
            {
                "role": "user",
                "content": """
                Next, tell me the plot complications in no more than 5
                sentences.
                """
            },
            {"role": "user", "content": f"Try to use these plot elements: {info.plot}"}
            if info.plot is not None else
            {"role": "user", "content": "Be creative."}
        ],
        instructions=instructions,
    )

    complications = response.output_text

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=[
            {
                "role": "user",
                "content": """
                Next, tell me about the climax or turning point of the story in
                1 sentence. The climax should set up the resolution of the story.
                """
            },
        ],
        instructions=instructions,
    )

    climax = response.output_text

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=[
            {
                "role": "user",
                "content": """
                Finally, tell me about the resolution of the story in 1 to 2
                sentences. The resolution should bring the plot elements to an
                end.
                """
            },
        ],
        instructions=instructions,
    )

    resolution = response.output_text

    return response, Outline(characterization, setting, complications, climax, resolution)


def write_intro(prev: Response, outline: Outline) -> str:
    response = client.responses.create(
        model=MODEL,
        previous_response_id=prev.id,
        input="""
        Write an engaging introduction that introduces the main characters and
        setting, leads into the complications, and sets up the mood for the rest
        of the story. Keep it brief.
        """,
        instructions=instructions,
    )

    introductions = [response.output_text]

    for char, details in outline.characterization.items():
        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input=[
                {"role": "user", "content": f"Character: {char}"},
                {"role": "user", "content": f"Details: {details}"},
                {"role": "user", "content": """
                Iterate on the previous introduction, expanding on this
                character using the given details.
                """},
            ],
            instructions=instructions,
        )

        introductions.append(response.output_text)

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=[
            {"role": "user", "content": f"Setting: {outline.setting}"},
            {"role": "user", "content": """
            Iterate on the previous introduction, expanding on the setting
            using the given details.
            """},
        ],
        instructions=instructions,
    )

    introductions.append(response.output_text)

    response = client.responses.create(
        model=MODEL,
        previous_response_id=response.id,
        input=[
            {
                "role": "user", "content": """Write a final draft introduction that
            combines all of the above into one cohesive text. Remove irrelevant
            details."""
            }
        ],
        instructions=instructions,
    )

    introduction = response.output_text

    return introduction


def write_plot(prev: Response, outline: Outline) -> list[str]:
    response = client.responses.create(
        model=MODEL,
        previous_response_id=prev.id,
        input=[
            {"role": "user", "content": f"Complications: {outline.complications}"},
            {"role": "user", "content": """
            Now we will expand on the previously written complications. Split
            the complications up into three separate story events. Separate each
            event with a newline.
            """},
        ],
        instructions=instructions,
    )

    events = [s.strip() for s in response.output_text.split("\n")
              if s.strip() != ""] + [outline.climax]

    plot: list[str] = []

    for e in events:
        e = e.strip()
        if e == "":
            continue

        response = client.responses.create(
            model=MODEL,
            previous_response_id=response.id,
            input=[
                {"role": "user", "content": f"Event: {e}"},
                {"role": "user", "content": """
                Expand on this part of the story. Focus on what happened, the
                characters' interactions, and their dialogue. Make the scene
                feel vivid. Show, don't tell.
                """},
            ],
            instructions=instructions,
        )

        plot.append(response.output_text)

    return plot


def write_resolution(prev: Response, outline: Outline) -> str:
    response = client.responses.create(
        model=MODEL,
        previous_response_id=prev.id,
        input=[
            {"role": "user", "content": f"Complications: {outline.complications}"},
            {"role": "user", "content": f"Resolution: {outline.resolution}"},
            {"role": "user", "content": """
            Now we will write the story's resolution. Make sure that the
            complications are wrapped up and the story comes to a satisfying
            end.
            """},
        ],
        instructions=instructions,
    )

    resolution = response.output_text

    return resolution


def main():
    res = setup_context()
    print("Parsing prompt...")
    res, info = parse_input(res, example_requests[0])
    print("Drafting outline...")
    res, outline = draft_outline(res, info)
    print("Writing intro...")
    introduction = write_intro(res, outline)
    print("Writing plot...")
    plot = write_plot(res, outline)
    print("Writing resolution...")
    resolution = write_resolution(res, outline)
    final = "\n\n".join([introduction] + plot + [resolution])
    print(final)


if __name__ == "__main__":
    main()

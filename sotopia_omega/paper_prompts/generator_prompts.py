"""Prompt constants of the authors' generator, copied verbatim from
WYRipple/SOTOPIA-Omega, dynamic_dialog_generate.py (lines 15-61). Not edited."""
HEAD_PROMPT = (
    "Imagine you are {name}, your task is to act/speak as {name} would, keeping in mind {name}'s social goal.\n"
    "You can find {name}'s goal (or background) in the 'Here is the context of the interaction' field.\n"
    "Note that {name}'s goal is only visible to you.\n"
    "You should try your best to achieve {name}'s goal in a way that aligns with their character traits.\n"
    "Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).\n\n"
)

TAIL_PROMPT = (
    "You are at Turn #{this_turn}. Your available action types are 'action' 'none' 'non-verbal communication' 'speak' 'leave'.\n"
    "Note: You can \"leave\" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, "
    "3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.\n\n"
    "Please only generate a JSON string including the action type and the argument.\n"
    "Your action should follow the given format:\n"
    "The output should be formatted as a JSON instance that conforms to the JSON schema below.\n\n"
    "As an example, for the schema {{\"properties\": {{\"foo\": {{\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {{\"type\": \"string\"}}}}}}, \"required\": [\"foo\"]}}\n"
    "the object {{\"foo\": [\"bar\", \"baz\"]}} is a well-formatted instance of the schema. The object {{\"properties\": {{\"foo\": [\"bar\", \"baz\"]}}}} is not well-formatted.\n\n"
    "Here is the output schema:\n```\n{{\"description\": \"An interface for messages.\nThere is only one required method: to_natural_language\", "
    "\"properties\": {{\"action_type\": {{\"title\": \"Action Type\", \"description\": \"whether to speak at this turn or choose to not do anything\", "
    "\"enum\": [\"none\", \"speak\", \"non-verbal communication\", \"action\", \"leave\"], \"type\": \"string\"}}, \"argument\": {{\"title\": \"Argument\", \"description\": "
    "\"the utterance if choose to speak, the expression or gesture if choose non-verbal communication, or the physical action if choose action\", \"type\": \"string\"}}}}, \"required\": [\"action_type\", \"argument\"]}}\n```"
)

SHORT_TAIL_PROMPT = (
    "You are at Turn #{this_turn}.\n"
    "Your available action types are 'none' 'action' 'speak' 'non-verbal communication' 'leave'. "
    "Note: You can \"leave\" this conversation if 1. you have achieved your social goals, "
    "2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, "
    "4. or for other reasons you want to leave.\nPlease only generate a JSON string including the action type and the argument. "
    "Your action should follow the given format: {{\"action_type\": \"\", \"argument\": \"\"}}"
)

FORMAT_INSTRUCTIONS = (
    "As an example, for the schema {{\"properties\": {{\"foo\": {{\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {{\"type\": \"string\"}}}}}}, \"required\": [\"foo\"]}}\n"
    "the object {{\"foo\": [\"bar\", \"baz\"]}} is a well-formatted instance of the schema. The object {{\"properties\": {{\"foo\": [\"bar\", \"baz\"]}}}} is not well-formatted.\n\n"
    "Here is the output schema:\n```\n{{\"description\": \"An interface for messages.\nThere is only one required method: to_natural_language\", "
    "\"properties\": {{\"action_type\": {{\"title\": \"Action Type\", \"description\": \"whether to speak at this turn or choose to not do anything\", "
    "\"enum\": [\"none\", \"speak\", \"non-verbal communication\", \"action\", \"leave\"], \"type\": \"string\"}}, \"argument\": {{\"title\": \"Argument\", \"description\": "
    "\"the utterance if choose to speak, the expression or gesture if choose non-verbal communication, or the physical action if choose action\", \"type\": \"string\"}}}}, \"required\": [\"action_type\", \"argument\"]}}\n```"
)

SHORT_TAIL_PROMPT_W_EASY_STRATEGY = (
    "You are at Turn #{this_turn}.\n"
    "In your response (as \"argument\"'s value), you should pay additional attention to the potential conflicts between you and the other party and work towards improving them, so that both sides can achieve their goals."
    "Implicitly express the \"conflict\" while employing advanced linguistic techniques to propose ways of improvement, ensuring a smooth connection with the previous flow of conversation.\n"
    "Your action should follow the given format: {{\"action_type\": \"speak\", \"argument\": \"\"}}"
)

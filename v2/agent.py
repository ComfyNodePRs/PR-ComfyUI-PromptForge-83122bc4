"""Agentic writing (beta): the prompt is written as three turns, each reasoned freely and answered in JSON held to a schema.

Understand reads whatever was typed (loose words, ideas, instructions, asks to the writer) into facts to keep, asks to
act on and rules for this mode. Write turns that into the prompt: one paragraph, the H3 sections or a tag list. Edit
judges the draft sentence by sentence, and the cuts and replacements are applied to the draft itself, so what was good
stays word for word. A reply that does not fit its schema is written again under a llama.cpp grammar, which cannot leave the format.
"""
import json
import re

TEXT = {"type": "string"}
# short fields are cut off by the grammar, so none of them can run on
SHORT = {"type": "string", "maxLength": 200}
NOTE = {"type": "string", "maxLength": 600}
# the Distill writer's recommended sampling, and the room each turn has to reason in
SAMPLING = {"temperature": .6, "top_p": .95, "top_k": 20, "repetition_penalty": 1.0}
THINK_TOKENS = 1024
# a floor above this is filled with tags that fight each other
MIN_TAGS, MAX_TAGS = 25, 55
# one tag per item: without commas and a length limit a model packs the whole line into one string and repeats it
TAG = {"type": "string", "pattern": "^[^,\\n]{2,48}$"}
HOW = ("# How this conversation works\nYou work in turns. Each message asks for one turn; think it through briefly, then answer with only the JSON it asks for. "
       "The prompt text goes inside the JSON fields and follows the rules above.")
SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9\["\'<])')


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _list(item, least=0, most=40):
    return {"type": "array", "items": item, "minItems": least, "maxItems": most}


def shape(schema):
    """An example of the reply the schema asks for, for a writer answering without the grammar."""
    if schema["type"] == "object":
        return {name: shape(part) for name, part in schema["properties"].items()}
    if schema["type"] == "array":
        return [shape(schema["items"])]
    return 1 if schema["type"] == "integer" else "|".join(schema.get("enum", ["..."]))


def form(family, preset, sections):
    """(schema, instruction, assemble) of the prompt itself."""
    if sections:
        return (_object({name: TEXT for name in sections}),
                "Each field is one section of the prompt, without its heading. Shot labels such as [Shot 1] go inside the description.",
                lambda data: "\n\n".join(f"{name}:\n{data[name].strip()}" for name in sections))
    if family == "anima" or preset == "Anima Tags":
        return (_object({"tags": _list(TAG, MIN_TAGS, MAX_TAGS)}),
                "One short tag per item, every item different, in the template's order. Tag every fact first, then the visible details of one outfit, one pose and one view.",
                lambda data: ", ".join(dict.fromkeys(tag.strip().strip(",") for tag in data["tags"] if tag.strip())))
    return (_object({"prompt": TEXT}),
            "prompt: one flowing paragraph in the template's order, each sentence about something the sentences before it have not covered.",
            lambda data: " ".join(data["prompt"].split()))


def unwritten(facts, text):
    """Facts of which fewer than half the content words reach the text: a check that does not rely on the writer's own word."""
    have = {word[:5] for word in re.findall(r"[a-z0-9]+", text.lower())}
    missing = []
    for fact in facts:
        words = [word[:5] for word in re.findall(r"[a-z0-9]+", fact.lower()) if len(word) > 3 or word.isdigit()]
        if words and sum(word in have for word in words) < len(words) / 2:
            missing.append(fact)
    return missing


def sentences(text):
    """The text's sentences in order; a section heading stays a piece of its own."""
    return [piece for block in text.split("\n") for piece in ([block] if re.fullmatch(r"[a-z_]+:|", block) else SENTENCE_END.split(block))]


def apply(pieces, numbered, edits, additions):
    """The draft with the editor's cuts and replacements made and its additions put after the sentences they follow."""
    changes = {edit["n"]: edit for edit in edits if 1 <= edit["n"] <= len(numbered)}
    place = {index: number for number, index in enumerate(numbered, 1)}
    lines, line = [], []
    for index, piece in enumerate(pieces):
        number = place.get(index)
        if number is None:
            if line:
                lines.append(" ".join(line))
                line = []
            lines.append(piece)
            continue
        edit = changes.get(number)
        if not edit or edit["action"] == "keep":
            line.append(piece)
        elif edit["action"] == "replace" and edit["text"].strip():
            line.append(edit["text"].strip())
        line.extend(added["text"].strip() for added in additions if min(max(added["after"], 1), len(numbered)) == number and added["text"].strip())
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines).strip()


UNDERSTANDING = _object({"asking": NOTE, "facts": _list(SHORT), "asks": _list(SHORT, most=10), "rules": _list(SHORT, 1, 8), "plan": NOTE})


def converse(turn, system, request, mode, family, preset, sections, revisions, seed, temperature):
    """Runs the turns over `turn(messages, schema, temperature, seed, think)`; returns the prompt text and a record of each turn."""
    schema, instruction, assemble = form(family, preset, sections)
    tagged = "tags" in schema["properties"]
    kind = "tag line" if tagged else "prompt"
    messages = [{"role": "system", "content": system + "\n\n" + HOW}]
    steps = []

    def ask(name, message, reply_schema):
        messages.append({"role": "user", "content": f"{message}\n\nAnswer with only JSON shaped like: {json.dumps(shape(reply_schema))}"})
        reply = turn(messages, reply_schema, SAMPLING["temperature"], seed + len(steps), THINK_TOKENS)
        messages.append({"role": "assistant", "content": reply})
        data = json.loads(reply)
        steps.append({"step": name, "reply": data})
        return data

    understood = ask("understand", f"Mode: {mode}\n\nWhat the user typed, exactly (it may be loose words, an idea, instructions or a request addressed to you):\n"
                     f"<<<\n{request}\n>>>\n\nTurn 1, prepare; do not write the {kind} yet.\n"
                     "asking: what the user wants from this, in one or two sentences.\n"
                     "facts: every concrete thing that has to be in the finished " + kind + ", one short item each, in the user's own words, none dropped "
                     "(people and how many, looks, clothing, pose, action, props, place, light, style, camera, spoken lines, exact text). With pictures attached, "
                     "add what they visibly show that the result needs, and only that.\n"
                     "asks: wishes addressed to you about the result, such as a mood or style to aim for, inventing something, length, or what to leave out. "
                     "Things the user does not want go here, never in facts. The mode line above, its clip length and frame shape included, is neither a fact nor an ask.\n"
                     "rules: the few rules this particular " + kind + " must follow, from the mode and the template.\n"
                     "plan: the one scene you will build: what you add to make it vivid, what each hand and body does, one main light and one viewpoint.",
                     UNDERSTANDING)
    # a thin request leaves room to invent; without a size the writer fills it with the same things said again
    length = " Aim for 150 to 220 words." if not (tagged or sections) and len(request.split()) < 50 else ""
    data = ask("write", f"Turn 2: write the {kind} from your preparation and the template. Every fact goes in unchanged; every ask is carried out, never "
               "quoted; every rule holds. Build on the facts as you planned with fitting detail that serves the scene, adding no new main subject or action "
               "unless the user asked you to invent one. Each person, object, light and action is described once. The text only describes the result: no "
               f"sentence about the rules, the request, the length or what is left out.{length} {instruction}", schema)
    text = assemble(data)
    understood["facts"] = list(dict.fromkeys(understood["facts"]))
    for _ in range(revisions):
        try:
            if tagged:
                tags = text.split(", ")
                missing = unwritten(understood["facts"], text)
                checked = ask("edit", "Turn 3: you are now a strict editor of the tag line. remove: every tag that contradicts another tag or the request (a second outfit, "
                              "a second hairstyle, two viewpoints or poses, a prop or rating nobody asked for) or only repeats another in other words; copy it exactly. "
                              "add: tags for facts and asks of turn 1 that no tag states; empty when nothing is missing."
                              + (" A word check finds no tag for: " + "; ".join(missing) + "." if missing else ""),
                              _object({"remove": _list(SHORT, most=25), "add": _list(TAG, most=15)}))
                dropped = {tag.strip().lower() for tag in checked["remove"]}
                edited = ", ".join(dict.fromkeys([tag for tag in tags if tag.lower() not in dropped] + checked["add"]))
                if edited == text or len(unwritten(understood["facts"], edited)) > len(missing):
                    break
                text = edited
                continue
            pieces = sentences(text)
            numbered = [index for index, piece in enumerate(pieces) if piece and not re.fullmatch(r"[a-z_]+:", piece)]
            listing = "\n".join(f"{number}. {pieces[index]}" for number, index in enumerate(numbered, 1))
            unmet = unwritten(understood["facts"], text)
            # naming what a sentence adds first is what makes a small writer see that one adds nothing
            edit = _object({"n": {"type": "integer"}, "new": SHORT, "issue": SHORT, "action": {"type": "string", "enum": ["keep", "cut", "replace"]}, "text": NOTE})
            checked = ask("edit", f"Turn 3: you are now a strict editor of this draft, one sentence at a time.\n{listing}\n\n"
                          "sentences: one entry for every number. new: the visible things this sentence is the first to say, in a few words, or \"\" when "
                          "earlier sentences already said all of it (the same light, fur, glow or object again with other adjectives is nothing new): cut that one. "
                          "issue: what is wrong with it, or \"\". A sentence is wrong when it says again what an earlier one says, contradicts an earlier one or the request (one hand in two places, two viewpoints, two light stories), changes a fact, talks about "
                          "the rules, the request or what is absent, crowds the scene with things that add nothing, or is vague filler. action: keep (text \"\"), cut, "
                          "or replace (text: the corrected sentence, with only what is new in it). add: for each fact or ask of turn 1 that no sentence carries, a "
                          "sentence that does and the number it follows; empty when nothing is missing."
                          + (" A word check finds no trace of: " + "; ".join(unmet) + "." if unmet else ""),
                          # a number the editor skips is kept, so a count that is a little off costs nothing
                          _object({"sentences": _list(edit, 1, len(numbered) + 4), "add": _list(_object({"after": {"type": "integer"}, "text": NOTE}), most=8)}))
            edited = apply(pieces, numbered, checked["sentences"], checked["add"])
            # an edit that loses more of the listed facts than it started with is dropped
            if edited == text or len(unwritten(understood["facts"], edited)) > len(unmet):
                break
            text = edited
        except ValueError as exc:
            steps.append({"step": "edit failed", "reply": str(exc)})
            break
    return text, steps

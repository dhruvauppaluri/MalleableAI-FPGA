"""Scripted chats for tools/f2/resident_run.py talks: what a person types, turn by turn, with changes of subject.   talks.py TOKENIZER.json OUT.json"""
import json, sys
from tokenizers import Tokenizer
from tools.f2.resident_run import turn_text
TALKS = {
 'coder': ["Write a Python function that reads a CSV file and returns the average of one column.", "Now make it skip empty cells and raise a clear error if the column does not exist.", "Add a small test for it with pytest.",
           "Off topic: how do I say 'the meeting is moved to Thursday' in Spanish?", "And how would I say it more formally, in an email?", "Back to the code. Write the function again, with type hints and a docstring."],
 'student': ["Explain photosynthesis to me like I am twelve.", "What happens to the oxygen?", "Give me three quiz questions about this, with answers.", "Can you solve 3x + 7 = 25 step by step?", "Make a harder one of the same kind and solve it."],
 'planner': ["Plan a three-day trip to Lisbon for two people who like food and walking.", "We only have two days now. Shorten it.", "What should we pack for April?", "Write a short message to my friend Ana that tells her the plan.", "Translate that message into German."],
 'researcher': ["What is the difference between correlation and causation?", "Give an example from medicine.", "How would a randomized trial settle it?", "Summarize what we discussed in four bullet points.", "Write the summary as JSON with the keys topic and points."],
 'spanish': ["Hola, ¿puedes ayudarme a practicar español?", "Cuéntame una historia corta sobre un perro que se pierde en Madrid.", "Now explain the past tenses you used in that story, in English.", "Escribe tres frases mías para practicar el pretérito imperfecto.", "Write a bash command that finds all files larger than 100 MB."],
 'paste': ["Here is a log. What went wrong?\n\n" + "\n".join(f"2026-12-2{d} 0{h}:15:0{h} worker-{h} {m}" for d in range(3) for h, m in enumerate(["INFO started", "INFO read 1200 rows from orders.csv", "WARN retry 1 of 3: connection reset by db-main", "WARN retry 2 of 3: connection reset by db-main", "ERROR gave up after 3 retries: could not write batch 17", "INFO rolled back batch 17"])),
           "What would you check first?", "Write a Python snippet that retries with a growing pause.", "Explain in one paragraph to a manager what happened."],
}
tokenizer = Tokenizer.from_file(sys.argv[1])
out = [dict(name=f'talk-{name}', tokens=160, turns=[tokenizer.encode(turn_text(words, not i), add_special_tokens=False).ids for i, words in enumerate(turns)]) for name, turns in TALKS.items()]
json.dump(out, open(sys.argv[2], 'w')); print(len(out), 'chats,', sum(len(t['turns']) for t in out), 'turns,', [sum(map(len, t['turns'])) for t in out], 'typed tokens')

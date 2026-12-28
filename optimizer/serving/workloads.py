"""Time-ordered request streams of eight workloads, for testing small guessers on a workload.

  python -m optimizer.serving.workloads requests OUT_DIR [--only NAME...] [--requests 400] [--seed 7] [--avoid TEXTS.json...] [--tests PROMPTS.json...]
  python -m optimizer.serving.workloads answers CHECKPOINT OUT_DIR [--only NAME...] [--answer 224] [--batch 24]

Each workload has 30 request patterns, written here. A pattern is filled with the facts of a subject of own_texts.FIELDS
(workload_facts.py) and with seeded numbers and names, so no request is written by a model. 20 patterns of a workload are seen and 10
unseen, chosen by hash. A subject belongs to one part only (train 60%, dev 15%, test 25%, ranked by hash of the workload and the subject).
Train and dev use seen patterns; test uses half seen and half unseen. The model answers the requests greedily in the served chat format.
Rows are written in time order: all train, then dev, then test. OUT_DIR/<workload>.json is the result; OUT_DIR/<workload>.requests.json
and <workload>.answers.json let a stopped run resume.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import time

from optimizer.serving.own_texts import FIELDS, Filter, words
from optimizer.serving.workload_facts import FACTS

WORKLOADS = ['python', 'code', 'documents', 'questions', 'maths', 'json', 'german', 'chinese']
SHARES = dict(train=0.6, dev=0.15, test=0.25)
PART_ORDER = dict(train=0, dev=1, test=2)
UNSEEN = 10
MONTHS_EN = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
MONTHS_DE = ['Januar', 'Februar', 'März', 'April', 'Mai', 'Juni', 'Juli', 'August', 'September', 'Oktober', 'November', 'Dezember']
NAMES_EN = ['Anna Smith', 'Tom Brown', 'Priya Shah', 'Lukas Meyer', 'Sofia Rossi', 'Omar Haddad', 'Mei Lin', 'Jack Turner', 'Elena Petrova', 'Samuel Okafor', 'Hannah Schmidt', 'Diego Lopez']
NAMES_DE = ['Anna Schulz', 'Jonas Weber', 'Lena Fischer', 'Markus Koch', 'Sophie Becker', 'Paul Hartmann', 'Julia Krüger', 'Felix Wagner']
NAMES_ZH = ['王伟', '李娜', '张强', '刘洋', '陈静', '杨磊', '赵敏', '黄俊']

PATTERNS = dict(
    python=[
        'Give me Python code that finds the smallest and the biggest {f1} value in a list of {things}.',
        'Write a Python class called {Cls} with the attributes {f1}, {f2} and {f3}, and a method that prints a short summary.',
        'Write pytest tests for a function that keeps only the {things} whose {f1} value is above {n}.',
        'Write a Python script that reads a CSV file of {things} with the columns {f1}, {f2} and {t1}, and prints the three rows with the largest {f1}.',
        'Here is my code. It should find the largest {f1} of all {things} but never looks at the last one. Find the bug and fix it:\n\ndef largest(items):\n    best = items[0]["{f1}"]\n    for i in range(len(items) - 1):\n        best = max(best, items[i]["{f1}"])\n    return best',
        'Explain what this Python code does, line by line:\n\nrows = sorted(things, key=lambda r: (r["{f1}"], r["{t1}"]))\nfirst = [r for r in rows if r["{f2}"] > {n}][:3]',
        'Refactor this function into a shorter version with a list comprehension and explain the change:\n\ndef big(items):\n    out = []\n    for x in items:\n        if x["{f1}"] > {n}:\n            out.append(x["{t1}"])\n    return out',
        'Use pandas to group a table of {things} by {t1} and compute the mean {f1} and the count for each group. Show the code.',
        'Write a Python generator that yields the {things} whose {f2} value is between {m} and {n}, without loading the whole list into memory.',
        'Create a Python decorator that logs how long the handling of one {thing} takes, and demonstrate it.',
        'Write a Python dataclass for one {thing} with the fields {f1}, {f2} and {t1}. Add a check that {f1} is never negative.',
        'Write a Python script that reads a JSON file of {things} and writes a CSV file with the columns {f1} and {f2}.',
        'Write a Python function that takes a list of {things} and returns a text table with the columns {t1} and {f1}, and show its output for three made-up entries.',
        'Fix this Python code. It should count the {things} for each {t1}, but it raises KeyError:\n\ncounts = dict()\nfor item in items:\n    counts[item["{t1}"]] += 1',
        'Write a Python program that asks the user for the {f1} and {f2} of one {thing}, checks that both are numbers, and saves them to an SQLite table.',
        'Write an argparse command line tool in Python that lists the {things} sorted by {f3}, with an option to show only the first {n}.',
        'Using collections.Counter, group a list of {things} by {t2} in Python and count each group.',
        'Write a Python module with a queue class for {things}, with the methods push, pop and peek, and unit tests for all three.',
        'Explain what a Python generator is, and give a short example that reads the {f1} of {things} one at a time.',
        'Rewrite this loop as a function with type hints:\n\nresult = []\nfor x in {f1}_list:\n    if x > {n}:\n        result.append(x * 2)',
        'In Python with type hints, compute the average {f2} of a list of {things}, giving None for an empty list.',
        'Write a context manager in Python that opens a file of {things}, yields the lines and closes the file, and write a test for it.',
        'Write a Python script that plots the {f1} of the {things} against their {f2} with matplotlib, with axis labels.',
        'What is the difference between a list and a tuple in Python? Answer with a short code example about {things}.',
        'Why is this Python code slow for {n},000 {things}, and how can I speed it up?\n\nfound = []\nfor a in items:\n    if a in others:\n        found.append(a)',
        'Show Python code that parses two date strings such as "{date}" and "{date2}" and counts the days between them.',
        'Explain the Python global interpreter lock in one paragraph, and give a code example with threads that process {things}.',
        'Write a small Python class hierarchy: a base class for the {things} and a subclass for a special kind, with a __repr__ method for each.',
        'Write a Python regular expression that finds entries such as "{f1}: {n}" in a log file and returns the numbers, and show three tests for it.',
        'Sort a Python list of {things} by {f1} and then by {t1}, and comment on the sort key.',
    ],
    code=[
        'Give me JavaScript code that picks the biggest {f1} value among many {things}.',
        'Define a TypeScript interface for one {thing} with the properties {f1}, {f2} and {t1}, plus a type guard.',
        'Implement in C: find the index of the {thing} with the biggest {f1} value in an array.',
        'Write a C++ class that stores {things} in a std::vector and removes those whose {f1} value is below {n}.',
        'Using a Go map, group {things} by {t1} and list the groups sorted by key.',
        'Write a Rust struct for one {thing} with {f1} and {f2}, and implement Display for it.',
        'Write an SQL query that lists the {things} with {f1} above {n}, grouped by {t1}, with the average {f2}.',
        'Create a bash loop that renames every item in a directory with the prefix {topic_snake} and a counter.',
        'This JavaScript should give back the {f1} of each {thing}, but it does not. Fix it:\n\nfunction values(items) {{\n  return items.map(i => i.{f1}.toString);\n}}',
        'This C code accesses memory outside the {f1} array when n is zero. Fix it:\n\nint last(int *{f1}, int n) {{\n  return {f1}[n - 1];\n}}',
        'Build a Go HTTP handler that serves the {things} as JSON including the {f1} property.',
        'In Rust, load {things} from a text file line by line and find the biggest {f1}, handling errors.',
        'Write an SQL schema with tables for {things} and their {t1}, with a foreign key and an index on {f1}.',
        'Write a shell one-liner that counts the lines in a log file that mention {thing}.',
        'Write a TypeScript generic function that removes duplicate {things} by their {t2}.',
        'Implement a C++ template that computes the median of a std::vector holding {f1} values.',
        'Review this Go code for a race condition and fix it:\n\nvar count{Cls} int\nfunc add{Cls}() {{\n    count{Cls}++\n}}\nfunc main() {{\n    for i := 0; i < {n}; i++ {{\n        go add{Cls}()\n    }}\n}}',
        'Write an Express route in JavaScript that stores a new {thing} with {f1} and {f2} and returns status 201.',
        'Show how struct and class differ in C++, using {things} in the demonstration.',
        'Define a Rust enum for the states of one {thing} record, plus a match that prints each state.',
        'Write a bash script that reads a CSV of {things} and prints the average of the {f1} column.',
        'Write an SQL query with a window function that ranks the {things} by {f1} within each {t1}.',
        'In C, parse a line such as "{n},{m}" into the {f1} and {f2} of one {thing}, with validation.',
        'Refactor this JavaScript callback code to use async and await:\n\nfunction load{Cls}(cb) {{\n  fetch{Cls}(function (d) {{ cb(d); }});\n}}',
        'Write a TypeScript class for {athing} cache with an expiry time in milliseconds.',
        'Add a Go table-driven unit test for code that computes the {f1} of one {thing}.',
        'Create a bash backup job that packs a directory of {things} data into a dated tar archive and deletes archives older than {n} days.',
        'Compare Go goroutines and Rust threads for a job on {things} in two short paragraphs.',
        'Sort a C++ vector of {things} using std::sort and a lambda, by {f1} and then {f2}.',
        'In Rust, give an Option holding the {f1} of the initial {thing} whose value exceeds {n}.',
    ],
    documents=[
        'Write a short email to my supplier about the {f1l} for our {things}, and ask for a reply by {date}.',
        'Draft a formal message to {name}, the {role}, regarding a delay in the work on {n} {things} that was due on {date}.',
        'Write a report section of about 150 words on {topic}, using these facts: {fact1} {fact2}',
        'Summarise this note in two sentences: {note}',
        'Record the outcome of a team discussion on {topic} as formal protocol, with owners and dates. Input: {note}',
        'Write a short guide for new staff on how to record {things}, mentioning the {t1l} and the {f1l}.',
        'Draft an application for a job as {role}, highlighting two achievements related to {topic}.',
        'Draft a memo informing all staff at {place} of a new rule concerning {things}, valid from {date}.',
        'Write a polite reply to a customer who asks about the {t2l} shown for one {thing} on {date}.',
        'Write an invitation to {event} for {name} and their team, with the date {date}.',
        'Turn these notes into a short report with a title and three headings: {note}',
        'Write an apology email to {name} for a late reply about {topic}, offering {amount} euros of credit.',
        'Draft a brief press release announcing {event}, with a catchy headline.',
        'Draft a complaint concerning a charge of {amount} euros from {place} dated {date}.',
        'Write a one-page handover document for a new {role} who takes over {topic}.',
        'Write a thank-you note to {name} for helping with {event}.',
        'Write an agenda for a one-hour meeting about {topic}, with three items and times.',
        'Create leaflet text on {topic} for visitors of {place}, ending with a call to action.',
        'Write a summary of this article for a newsletter in about 80 words: {note}',
        'Send the team a reminder that the {f1l} of the {things} needs checking by {date}.',
        'Write a formal request to {name} for access to the records on our {things}, and give a reason.',
        'Write a short business proposal to {name} for {athing} project costing {amount} euros.',
        'Write a message declining an invitation to {event} on {date}, politely.',
        'Write a status update on {topic}: what was done, what is still open, and the next date.',
        'Write a bulleted list of the key points of this note: {note}',
        'Compose an opinion piece for a local newspaper on {topic}, with two arguments.',
        'Create website copy presenting our {things}: a headline and two short paragraphs.',
        'Write an email confirming a booking at {place} for {n} people on {date}.',
        'Write a short report on the {f1l} of {n} {things}, with a conclusion.',
        'Write an out-of-office message for {name}, who is away until {date}.',
    ],
    questions=[
        'How does {topic} work, in simple terms?',
        'What are the main risks of {topic}?',
        'Why do {things} matter for everyday life?',
        'Is this statement accurate? {fact1} Justify your answer briefly.',
        'What is the history of {topic} in a few sentences?',
        'Can you give me three practical tips about {topic}?',
        'What kinds of {things} are there, and how do they differ?',
        'Should I buy one {thing} or rent one? What are the costs of each?',
        'How do I explain {topic} to a child of eight?',
        'What are the pros and cons of {topic} for a small town?',
        'What would happen if there were no {things} for a week?',
        'Give me a short list of questions to ask an expert on {topic}.',
        'What does a normal day look like for the {role}?',
        'Why is {event} important to the community?',
        'Recommend reliable sources for learning more on {topic}, and say why you trust them.',
        'How has {topic} changed in the last twenty years?',
        'What does {topic} cost an ordinary family each year? Give a rough estimate.',
        'What mistakes do people often make with {things}?',
        'Can you compare {topic} with a similar field in two sentences?',
        'What are the most common questions about {topic}?',
        'Why do some people dislike {topic}, and how would you answer them?',
        'Give me a simple rule of thumb for judging {things}.',
        'What are the first three steps to start a project on {topic}?',
        'Tell me a surprising fact about {topic} and why it is true.',
        'Summarise in one paragraph why {topic} matters.',
        'What would the world be like without {topic}?',
        'How are {things} usually counted or measured?',
        'What do {things} need to work well over many years?',
        'What is one myth about {topic}, and what is the truth?',
        'Before relying on one {thing}, what is worth checking?',
    ],
    maths=[
        'A shop sells {n} books about {things} at {a} euros each and gives {p} percent off the total. What is the price to pay?',
        'Solve for x: {a}x + {b} = {c}. Show the steps.',
        'A tank holds {n} litres and is filled at {m} litres per minute. How many minutes until it is full?',
        'Two dice are rolled {n} times. Roughly how often do you expect a sum of {sumd}, and why?',
        'The {f1l} of three {things} is {a}, {b} and {c}. What is the average?',
        'A car travels {n} km in {h} hours. What is its average speed?',
        'Find the area of a triangle with base {a} cm and height {b} cm.',
        'Is {n} a prime number? Explain how you know.',
        'Compute {a} squared minus {b} squared.',
        'A delivery van sets off at {time} and covers {n} km at {v} km/h. When does it get there?',
        'A rectangle has a perimeter of {per} cm and a length of {a} cm. What is its area?',
        'A list of {n} {things} is printed with {a} entries on each page. How many pages are needed?',
        'There are {a} groups of {b} {things}, plus {c} extra. How many {things} are there in total?',
        'Find the least common multiple of {a} and {b}.',
        'A box holds {a} red and {b} blue cards about {things}. What is the chance of drawing a red one?',
        'Divide {n} by {m}, round to two decimal places and explain the rounding rule.',
        'Simple interest: {amount} euros at {p} percent a year for {h} years. How much interest is earned?',
        'Compare the fractions {a}/{b} and {c}/{d}. Which is larger?',
        'A recipe uses {a}00 g of flour for {b} people. How much flour is needed for {c} people?',
        'The sum of two numbers is {sa} and their difference is {dif}. What are the numbers?',
        'If {n} photos of {things} cost {amount} euros altogether, what is the price of one? Show the working.',
        'What is {p} percent of {n}?',
        'Find the roots of x squared minus {sa}x + {p2} = 0. Show each step.',
        'The price of a report on {things} rises by {p} percent and then falls by {p} percent. Starting from {amount} euros, is the final price the same?',
        'Work out {a} times {b}, minus {c}, divided by {d}.',
        'How many minutes are {h} hours and {m} minutes?',
        'It is {temp} degrees and cools by {a} degrees each hour. What is the temperature {h} hours later?',
        'A class has {n} pupils and {p} percent of them play football. How many play football?',
        'Find the median of {a}, {b}, {c}, {d} and {e}.',
        'Explain step by step how to find the area of a circle with radius {n} cm.',
    ],
    json=[
        'Extract the names, dates and amounts from this text as JSON: {text}',
        'Turn this text into JSON with the keys "people", "dates" and "amounts". Reply with the JSON only: {text}',
        'Read this text and return a JSON array with one object per sentence, each with the fields "sentence" and "numbers": {text}',
        'Make a JSON record of this text with the keys "title", "entities" and "dates". Return valid JSON only: {text}',
        'Convert this into JSON with the keys "subject", "date" and "value", one entry for each fact: {text}',
        'Put the names, dates and numbers of this text into JSON. Explain nothing, just the JSON: {text}',
        'Extract every number in this text as a JSON object whose keys say what each number counts: {text}',
        'Return the places and events in this text as a JSON list of objects with "name" and "type": {text}',
        'Turn this into a JSON object with a key for each sentence number, starting at 1: {text}',
        'Summarise this text as JSON with the keys "summary", "people" and "date", in at most 40 words: {text}',
        'Parse this text and output a JSON array of records with the fields "who", "when" and "how_much": {text}',
        'Write a JSON config file for a program that tracks {things}, with the keys {f1}, {f2} and {f3}, and sensible default values.',
        'Write an example JSON record for one {thing} with the fields {f1}, {f2}, {t1} and {t2}.',
        'Write a JSON schema for {athing} record that requires {f1} and {f2} and allows {t1} as an optional text field.',
        'Give me a JSON list of three sample {things}, each with {f1} and {t1}.',
        'Write a JSON file that describes the {role} at {place}, with the keys name, role, place and {f1}.',
        'Extract the facts from this text as a JSON object. Use arrays for names, dates and amounts. Output only valid JSON: {text}',
        'Read the following text and give JSON with the fields "event", "location" and "date", using null when a value is missing: {text}',
        'Make a JSON object from this text, keeping numbers as numbers and dates as ISO strings: {text}',
        'Write a JSON config for the database that stores {things}, with the keys host, port, table and timeout.',
        'Write a JSON document that lists two {things} with their {f1} and {f2}.',
        'Convert this text into a list of key-value pairs in JSON, one pair per fact: {text}',
        'Output a JSON object with the keys "names", "amounts" and "dates" for this text: {text}',
        'Show the JSON an API might send back when asked for the {thing} with id {n}.',
        'Turn the following into JSON, where each item has "name", "amount" and "date": {text}',
        'Return the amounts in this text as JSON, with their currency: {text}',
        'Create a JSON file with the default settings for the {role} who manages {things}, with keys for {f1} and {t2}.',
        'Produce a JSON object describing {topic}, with at least six properties.',
        'Put this text into JSON with a "sentences" array and a "count" field: {text}',
        'Read this text and return JSON with the name of each person as a key and their date as the value: {text}',
    ],
    german=[
        'Schreibe eine höfliche E-Mail an {name}. {Event} findet am {date} statt. Bitte bestätige das.',
        'Was ist {topic}? Antworte in drei kurzen Sätzen.',
        'Welche Vorteile und Nachteile hat {topic}? Antworte als Liste.',
        'Schreibe eine kurze Geschichte über {thing}, die in einer Stadt spielt.',
        'Wie viele {thing} gibt es ungefähr in Deutschland? Erkläre deine Schätzung.',
        'Rechne aus: In einer Liste stehen {n} {thing}. {m} davon werden gestrichen. Wie viele bleiben übrig?',
        'Schreibe ein Gedicht mit vier Zeilen über {thing}.',
        'Was sind {thing}? Antworte so, dass es ein Kind von acht Jahren versteht.',
        '{Role} möchte am {date} über {thing} sprechen. Schreibe dafür eine kurze Ankündigung.',
        '{Event} war das Thema beim letzten Treffen. Schreibe ein kurzes Protokoll mit Teilnehmern und Beschlüssen.',
        'Erstelle einen Lernplan mit fünf Schritten. Thema: {topic}.',
        '{Event} beginnt am {date}. Schreibe eine kurze Einladung an {name}.',
        'Schreibe eine Reklamation an {name}: Die Rechnung über {amount} Euro ist falsch. Es geht um {thing}.',
        '{Topic} ist wichtig für den Alltag. Schreibe drei Stichpunkte dazu.',
        'Eine Liste enthält {n} {thing}, {m} davon sind schon geprüft. Wie viel Prozent sind das?',
        'Schreibe ein kurzes Interview. Befragt wird {role}. Thema: {topic}.',
        'Erkläre in einfachen Worten, wie {topic} funktioniert.',
        'Für jeden Eintrag braucht man {a} Minuten. Wie lange dauert eine Liste mit {n} Einträgen? Thema der Liste: {thing}.',
        'Erstelle eine Checkliste mit fünf Punkten. Thema: {thing}.',
        'Am {date} ändern sich die Öffnungszeiten. Ort: {place}. Schreibe eine kurze Nachricht an die Mitarbeiter.',
        'Schreibe ein kurzes Gespräch zwischen zwei Freunden über {thing}.',
        'Nenne drei Fragen, die man sich stellen kann. Thema: {topic}.',
        'Erstelle eine Tabelle mit fünf Beispielen. Thema: {thing}.',
        'Welche Fehler passieren oft, wenn man {thing} zählt? Nenne drei.',
        'Berechne den Zinsbetrag: {amount} Euro bei {p} Prozent für ein Jahr. Das Geld ist für {thing} gedacht.',
        'Ein Kunde hat eine Frage. Betreff: {thing}. Schreibe eine freundliche Antwort, die einen Termin am {date} vorschlägt.',
        'Welche Regeln gelten für {thing} in einer kleinen Firma? Nenne vier Regeln.',
        '{Event} ist das Thema. Schreibe eine Pressemitteilung in drei kurzen Absätzen.',
        'Schreibe eine Nachricht an {name}: Der Termin zum Thema {thing} verschiebt sich auf den {date}.',
        'Schreibe ein Rätsel, dessen Lösung {topic} ist.',
    ],
    chinese=[
        '请写一封简短的邮件给{name}，告诉对方{event}的时间是{date}。',
        '{topic}是什么？请用三句话回答。',
        '{topic}有哪些优点和缺点？请列一个表。',
        '请解释一下什么是{thing}，并举一个例子。',
        '请写一个关于{thing}的短故事，不超过一百字。',
        '清单上一共有{n}项{thing}记录，删掉了{m}项，还剩几项？请列出计算过程。',
        '请把这条关于{thing}的记录整理成表格：负责人{name}，日期{date}，金额{amount}元。',
        '{role}的工作中经常涉及{thing}，请帮忙写一份一周的工作计划。',
        '请写一段介绍{place}的文字，两段即可。',
        '请用简单的话向八岁的孩子解释{topic}。',
        '请写一份关于{event}的新闻稿，三段即可。',
        '请给出五条关于{topic}的学习建议。',
        '请写一份会议纪要，主题是{topic}，包括决定和负责人{name}。',
        '{name}要在{date}前整理好{n}条{thing}记录，请写一条提醒。',
        '一笔和{thing}有关的费用是{amount}元，打{z}折后要付多少钱？',
        '请列出{topic}历史上的三个关键时间点。',
        '请用Python写一个函数，统计列表中{thing}的数量。',
        '请写一份关于{thing}的注意事项清单。',
        '我对{topic}很感兴趣，你能推荐三本入门书吗？',
        '请描述一下{role}的一天。',
        '请写一封道歉信给{name}，因为{event}延期了。',
        '请把这段话改得更正式：我们下周再谈{topic}的事情。',
        '请用表格列出三种常见的{thing}以及它们的特点。',
        '请给{place}的新员工写三条注意事项。',
        '请写一个简单的SQL查询，统计{thing}的数量。',
        '请用三句话解释{topic}对日常生活的影响。',
        '如果一个星期没有{thing}，会发生什么？请分析一下。',
        '请写一个关于{topic}的问答题，并给出答案。',
        '{name}在{place}工作，请写一段自我介绍。',
        '处理一条{thing}记录要{a}分钟，处理{n}条要多少分钟？请列出算式。',
    ],
)


def ranking(workload):
    return sorted(FIELDS, key=lambda subject: sha256(f'{workload} {subject}'.encode()).hexdigest())


def subject_parts(workload):
    order = ranking(workload)
    train, dev = round(len(order) * SHARES['train']), math.ceil(len(order) * SHARES['dev'])
    names = ['train'] * train + ['dev'] * dev + ['test'] * (len(order) - train - dev)
    return dict(zip(order, names))


def part_of(workload, subject):
    return subject_parts(workload)[subject]


def quotas(total):
    train, dev = round(total * SHARES['train']), round(total * SHARES['dev'])
    return dict(train=train, dev=dev, test=total - train - dev)


def pattern_split(workload):
    """(seen, unseen) pattern indices: the 10 patterns with the lowest hash are unseen."""
    ranked = sorted(range(len(PATTERNS[workload])), key=lambda i: sha256(f'{workload} pattern {i}'.encode()).hexdigest())
    unseen = sorted(ranked[:UNSEEN])
    return [i for i in range(len(PATTERNS[workload])) if i not in unseen], unseen


def cap(text):
    return text[:1].upper() + text[1:]


def values(workload, subject, rng):
    f = FACTS[subject]
    v = dict(n=rng.randint(100, 999), m=rng.randint(2, 99), p=rng.randint(5, 40), z=rng.randint(6, 9), h=rng.randint(2, 9), v=rng.randint(30, 120),
             temp=rng.randint(10, 30), amount=rng.randint(20, 4000), sumd=rng.randint(2, 12), time=f'{rng.randint(6, 11):02d}:{rng.choice(["00", "15", "30", "45"])}')
    for name in 'abcde':
        v[name] = rng.randint(2, 19)
    r1, r2 = sorted(rng.sample(range(2, 20), 2), reverse=True)
    v.update(r1=r1, r2=r2, sa=r1 + r2, dif=r1 - r2, p2=r1 * r2, per=2 * (v['a'] + v['b']))
    if workload == 'german':
        names, month = NAMES_DE, MONTHS_DE
        v['date'], v['date2'] = (f'{rng.randint(1, 28)}. {rng.choice(month)} {rng.randint(2024, 2029)}' for _ in range(2))
    elif workload == 'chinese':
        names = NAMES_ZH
        v['date'], v['date2'] = (f'{rng.randint(2024, 2029)}年{rng.randint(1, 12)}月{rng.randint(1, 28)}日' for _ in range(2))
    else:
        names, month = NAMES_EN, MONTHS_EN
        v['date'], v['date2'] = (f'{rng.randint(1, 28)} {rng.choice(month)} {rng.randint(2024, 2029)}' for _ in range(2))
    v['name'], v['name2'] = rng.sample(names, 2)
    if workload in ('german', 'chinese'):
        topic, thing, role, place, event, unit = f['de' if workload == 'german' else 'zh']
        v.update(topic=topic, thing=thing, things=thing, role=role, place=place, event=event, unit=unit)
    else:
        thing, things = f['thing']
        v.update(topic=subject, thing=thing, things=things, role=f['role'], place=f['place'], event=f['event'], unit=f['unit'])
        v['topic_snake'] = subject.replace(' ', '_')
        v['Cls'] = ''.join(part.capitalize() for part in thing.split())
        v['athing'] = ('an ' if thing[0] in 'aeiou' else 'a ') + thing
        for i, (snake, plain) in enumerate(f['fields'], 1):
            v[f'f{i}'], v[f'f{i}l'] = snake, plain
        for i, (snake, plain) in enumerate(f['texts'], 1):
            v[f't{i}'], v[f't{i}l'] = snake, plain
        v['fact1'], v['fact2'] = f['facts']
        v['note'] = f"{v['fact1']} {v['fact2']} {v['name']} wrote this on {v['date']}."
        sentences = [f"{v['name']} from {v['place']} signed a deal for {v['amount']} euros on {v['date']}.",
                     f"{v['name2']} counted {v['n']} {things} on {v['date2']}.",
                     f"Preparations for {v['event']} continue.",
                     f"The {v['role']} named {v['name']} wrote the report.",
                     v['fact1'], v['fact2']]
        first = rng.randrange(2)  # every text holds a sentence with a name, a number and a date
        chosen = [sentences[first], *rng.sample(sentences[:first] + sentences[first + 1:], rng.randint(1, 4))]
        v['text'] = ' '.join(rng.sample(chosen, len(chosen)))
    v.update(Topic=cap(v['topic']), Thing=cap(v['thing']), Role=cap(v['role']), Place=cap(v['place']), Event=cap(v['event']))
    return v


def fill(workload, index, subject, rng):
    return PATTERNS[workload][index].format_map(values(workload, subject, rng))


def interleave(pools, order, quota):
    """Round the subjects in ``order`` and take one item from each in turn, until the quota or the pools run out."""
    left = {subject: list(pools.get(subject, [])) for subject in order}
    out = []
    while len(out) < quota:
        if not any(left.values()):
            break
        for subject in order:
            if left[subject] and len(out) < quota:
                out.append((subject, left[subject].pop(0)))
    return out


def requests_for(workload, args, keep, stats):
    rng = random.Random(f'{args.seed}-{workload}')
    parts = subject_parts(workload)
    seen, unseen = pattern_split(workload)
    items = []
    for part, need in quotas(args.requests).items():
        subjects = [s for s in FIELDS if parts[s] == part]
        order = random.Random(f'{args.seed}-{workload}-{part}').sample(subjects, len(subjects))
        pools, short = {}, []
        used = dict.fromkeys(range(len(PATTERNS[workload])), 0)
        for turn in range(math.ceil(need / len(subjects))):
            for start, subject in enumerate(order):
                if turn * len(order) + start >= need:
                    break
                is_unseen = part == 'test' and (start + turn) % 2 == 0  # every round of interleave is half unseen
                allowed = unseen if is_unseen else seen
                least = min(used[i] for i in allowed)
                for attempt in range(60):
                    # the least used pattern, so that patterns stay balanced; any allowed one once the filter has refused a few
                    index = rng.choice([i for i in allowed if used[i] == least] if attempt < 3 else allowed)
                    text = fill(workload, index, subject, rng)
                    stats['candidates'] += 1
                    if keep(text):
                        used[index] += 1
                        pools.setdefault(subject, []).append((text, index, is_unseen))
                        break
                    stats['dropped'] += 1
                else:
                    short.append(subject)
        chosen = interleave(pools, order, need)
        if len(chosen) < need:
            print(f'{workload} {part}: only {len(chosen)} of {need} requests', flush=True)
        if short:
            print(f'{workload} {part}: the filter left no request in a turn of: {short}', flush=True)
        items += [dict(part=part, subject=subject, request=text, pattern=index, unseen=is_unseen) for subject, (text, index, is_unseen) in chosen]
        print(f'{workload} {part}: {len(chosen)} requests, {len(subjects)} subjects', flush=True)
    return items


def make_filter(avoid, tests):
    if avoid:
        return Filter(avoid, tests)
    # own_texts.Filter with no --avoid files would drop every text (its empty subject pattern matches at any word boundary)
    keep = Filter.__new__(Filter)
    keep.subject = re.compile(r'(?!)')
    keep.tests = [words(text) for name in tests for turns in json.load(open(name)).values() for who, text in turns if who == 'user']
    keep.seen = set()
    return keep


def row(workload, part, subject, request, prompt, output, pattern, unseen):
    return dict(task=workload, source=f'{workload} {subject}', subject=subject, part=part, request=request, prompt=list(prompt), output=list(output),
                pattern=pattern, unseen=unseen)


def in_time_order(rows):
    return sorted(rows, key=lambda r: PART_ORDER[r['part']])


def save(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def user(tok, text):
    return tok(f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False).input_ids


def generate(model, tok, prompts, most, device):
    import torch
    end = tok.convert_tokens_to_ids('<|im_end|>')
    width = max(map(len, prompts))
    ids, mask = torch.full((len(prompts), width), tok.pad_token_id, dtype=torch.long), torch.zeros(len(prompts), width, dtype=torch.long)
    for k, p in enumerate(prompts):
        ids[k, width - len(p):], mask[k, width - len(p):] = torch.tensor(p), 1
    with torch.no_grad():
        y = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=most, eos_token_id=end, pad_token_id=tok.pad_token_id,
                           do_sample=False, temperature=None, top_p=None, top_k=None)
    outs = []
    for new in y[:, width:].tolist():
        outs.append(new[:new.index(end) + 1] if end in new else new)
    return outs


def free_cache(device):
    import torch
    if device == 'cuda':
        torch.cuda.empty_cache()
    elif device == 'mps':
        torch.mps.empty_cache()


def answers_for(items, model, tok, device, args, path, stats):
    prompts = [user(tok, item['request']) for item in items]
    got = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
    todo = sorted((i for i in range(len(items)) if i not in got), key=lambda i: len(prompts[i]))
    started = time.time()
    for first in range(0, len(todo), args.batch):
        part = todo[first:first + args.batch]
        for i, answer in zip(part, generate(model, tok, [prompts[i] for i in part], args.answer, device)):
            got[i] = answer
        stats['answer'] += sum(len(got[i]) for i in part)
        batches = first // args.batch + 1
        last = first + args.batch >= len(todo)
        if batches % 3 == 0 or last:
            save(path, {str(i): ids for i, ids in got.items()})
        if batches % 5 == 0 or last:
            print(f'answers {len(got)} of {len(items)}, {round(stats["answer"] / max(time.time() - started, 1e-9), 1)} tok/s', flush=True)
        if batches % 10 == 0:
            free_cache(device)
    return [(prompts[i], got[i]) for i in range(len(items))]


def write_requests(workload, args, out):
    path = out / f'{workload}.requests.json'
    if path.exists():
        print(workload, 'requests exist, skipped', flush=True)
        return
    stats = dict(candidates=0, dropped=0)
    items = requests_for(workload, args, make_filter(args.avoid, args.tests), stats)
    save(path, items)
    print(f'{workload}: Filter (avoid, tests, repeats) dropped {stats["dropped"]} of {stats["candidates"]} candidates', flush=True)


def answer_workload(workload, model, tok, device, args, out):
    final, path = out / f'{workload}.json', out / f'{workload}.requests.json'
    if final.exists():
        print(workload, 'exists, skipped', flush=True)
        return
    if not path.exists():
        raise SystemExit(f'{path} is missing: run the requests command first')
    items = json.loads(path.read_text())
    stats = dict(answer=0)
    started = time.time()
    pairs = answers_for(items, model, tok, device, args, out / f'{workload}.answers.json', stats)
    rows = [row(workload, item['part'], item['subject'], item['request'], prompt, output, item['pattern'], item['unseen'])
            for item, (prompt, output) in zip(items, pairs)]
    save(final, in_time_order(rows))
    (out / f'{workload}.answers.json').unlink(missing_ok=True)
    print(f'{workload}: {len(rows)} rows; answers {round(stats["answer"] / max(time.time() - started, 1e-9), 1)} tok/s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    req = sub.add_parser('requests', help='write OUT_DIR/<workload>.requests.json; needs no model')
    req.add_argument('out_dir', type=Path)
    req.add_argument('--only', nargs='+', choices=WORKLOADS)
    req.add_argument('--requests', type=int, default=400)
    req.add_argument('--seed', type=int, default=7)
    req.add_argument('--avoid', nargs='*', default=[])
    req.add_argument('--tests', nargs='*', default=[])
    ans = sub.add_parser('answers', help='answer OUT_DIR/<workload>.requests.json and write OUT_DIR/<workload>.json; resumes')
    ans.add_argument('checkpoint')
    ans.add_argument('out_dir', type=Path)
    ans.add_argument('--only', nargs='+', choices=WORKLOADS)
    ans.add_argument('--answer', type=int, default=224)
    ans.add_argument('--batch', type=int, default=24, help='1 to 128')
    args = parser.parse_args()
    if args.command == 'requests':
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for workload in args.only or WORKLOADS:
            write_requests(workload, args, args.out_dir)
        return
    if not 1 <= args.batch <= 128:
        parser.error('--batch must be 1 to 128')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float16).to(device).eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for workload in args.only or WORKLOADS:
        answer_workload(workload, model, tok, device, args, args.out_dir)


if __name__ == '__main__':
    main()

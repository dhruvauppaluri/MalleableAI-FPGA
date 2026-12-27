"""Texts for training a guesser on many kinds of request: hand-written patterns, greedy answers of the model itself.

  python -m optimizer.serving.broad_texts CHECKPOINT OUT.json [--seconds 2700] [--seed 0] [--threads 6]

A request fills a pattern with subjects, in English for about 60% and in eight other languages for the rest. ``source`` is the
subject, so draft_train.is_validation holds out whole subjects. The test prompts of tools/f2/prompts are not used here.
"""
import argparse
import json
import random
import time

import torch


def split(text):
    return [' '.join(part.split()) for part in text.split(';') if part.strip()]


THINGS = split('''bicycles; volcanoes; tea; the heart; bridges; bees; money; sleep; glass; rivers; maps; trains; bread; the moon; sharks; forests; clocks; paper; vaccines; batteries; chess;
elections; deserts; earthquakes; music; cheese; submarines; gravity; whales; steel; satellites; tides; languages; coffee; mountains; museums; lightning; salt; robots; solar panels; the brain; football; rain;
castles; plastics; spiders; printing; ships; memory; the Roman Empire; antibiotics; ballet; concrete; the stock market; owls; perfume; tunnels; radio; the kidneys; jazz; gold; wind turbines; dreams; ice; libraries''')
PLACES = split('Lisbon; Kyoto; Iceland; Cairo; Peru; Vienna; Morocco; Scotland; Vietnam; Chicago; Norway; Athens; Istanbul; Cape Town; Montreal; Naples')
PEOPLE = split('my boss; a neighbour; my teacher; a hotel; my sister; the city council; a customer; my doctor; a friend who moved away; a supplier; an airline; my football team')
MATTERS = split('''a delayed delivery; a wrong invoice; a broken window; changing an appointment; a thank-you for help; an apology for missing a meeting; asking for a day off; a noisy night; a lost suitcase;
an invitation to dinner; a complaint about a refund; a reference for a job; a question about opening hours; cancelling a membership; news about a new baby''')
PROGRAMS = split('''reverse the words of a sentence; find duplicates in a list; read a configuration file; compute prime numbers; merge two sorted lists; count words in a text; validate an email address; draw a simple bar chart as text;
convert temperatures; parse dates; simulate rolling dice; keep a to-do list; download nothing but list the files of a folder; find the shortest path in a grid; sort people by age and name; cache the results of a function; compute a
moving average; check balanced brackets; encrypt a text with a Caesar cipher; compute the median; split a bill; remove HTML tags; play tic-tac-toe; count vowels; compute a checksum; find the longest common prefix; rotate a matrix''')
CODES = split('Python; JavaScript; Java; C; C++; C#; Go; Rust; Ruby; Kotlin; Swift; PHP; TypeScript; R; Haskell; Lua')
TABLES = split('students(id, name, year); grades(student_id, course, mark)|books(id, title, author_id); authors(id, name, country)|flights(id, origin, destination, departs, seats); bookings(flight_id, passenger)|staff(id, name, team, salary); teams(id, name)|sensors(id, room); readings(sensor_id, taken_at, value)'.replace(';', ' and').replace('|', ';'))
ASKS = split('the average for each group; the ten largest entries; rows without a match in the other table; a running total by day; the second highest value; duplicates; the change against the previous month; the share of each group in the total')
WORRIES = split('''I cannot concentrate at work; my plants keep dying; I am nervous before exams; my flatmate never cleans; I want to eat less sugar; I forget names; my dog barks at night; I want to save for a car; I wake up tired; I argue with my brother;
I start projects and never finish; I have to give a speech; my back hurts from sitting; I am moving to a new city alone; my child refuses vegetables; I spend too long on my phone''')
ENGLISH = [
    'What is the difference between {thing} and {thing2}? Answer in a table.', 'Explain {thing} to a child of eight.', 'Give me five surprising facts about {thing}.', 'How did people think about {thing} two hundred years ago?',
    'Write a quiz with five questions about {thing}, with answers.', 'Who first studied {thing}, and what did they find?', 'What would happen if there were no {thing}?', 'Write a short poem about {thing}.', 'Write a limerick about {thing}.',
    'List the advantages and disadvantages of {thing}.', 'Write a paragraph about {thing} for a school newspaper.', 'Explain the science behind {thing} step by step.', 'Is it true that {thing} are changing because of the climate? Explain what is known.',
    'Plan three days in {place} for a family with two children.', 'What should I pack for a trip to {place} in November?', 'Compare {place} and {place2} for a week of holiday.', 'Describe a morning in {place} in the style of a novel.', 'What dishes should I try in {place}?',
    'Write a letter to {person} about {matter}.', 'Write a short, friendly message to {person} about {matter}.', 'Write a formal email to {person} about {matter}, and suggest a subject line.',
    'Write a {code} program to {program}. Explain the main parts.', 'Show me how to {program} in {code}.', 'I wrote a {code} program to {program}, but it is slow. What should I check first?', 'Write tests for a {code} function that should {program}.', 'Compare how {code} and {code2} would {program}.',
    'I have the tables {table}. Write an SQL query for {ask}.', 'Given {table}, how do I get {ask} in SQL? Explain the query.',
    'I need advice: {worry}.', '{worry}. What can I do this week?', 'What questions should I ask myself if {worry}?',
    'A shop sells {n1} kg of apples at {n2} cents a kg and gives {n3}% discount. What is the total? Show the steps.', 'Solve for x: {n1}x + {n2} = {n3}. Show the steps.', 'If {n1} workers need {n2} days, how long do {n3} workers need? Explain.',
    'What is {n1} times {n2}, minus {n3}? Work it out step by step.', 'A tank holds {n2} litres and loses {n1} litres an hour. When is it below {n3} litres?', 'What is the probability of rolling a sum of {small} with two dice? Explain.',
    'Write a speech of one minute about {thing}.', 'Write a product description for a toy about {thing}.', 'Give me ten names for a shop that sells things about {thing}.', 'Write a dialogue in a shop between a customer and a seller about {thing}.',
    'Write a scene for a play in which two strangers talk about {thing}.', 'Make a timeline of the history of {thing}.', 'Write a news report about {thing} from the year 2090.', 'Summarise what everyone should know about {thing} in five bullet points.',
    'Translate into {language}: "I would like to know more about {thing}. Where can I read about it?"', 'How do I say "{matter}" in {language}? Give two examples.', 'Give me a weekly plan to learn about {thing} in one hour a day.', 'Write a riddle whose answer is {thing}.',
    'Write a recipe that needs only {small} ingredients and explain each step.', 'Argue for and against spending public money on {thing}.', 'Write instructions for a board game about {thing}.', 'Write a regular expression that matches a number with {small} digits, and explain it.', 'Write a JSON example that describes {thing}, with at least eight fields.']
OTHERS = {
    'German': (split('Fahrräder; Vulkane; Tee; das Herz; Brücken; Bienen; Geld; Schlaf; Glas; Züge; Brot; Haie; Wälder; Uhren; Erdbeben; Käse; Wale; Batterien; Schach; Wüsten; der Regen; Burgen; Musik; Impfungen; Träume'),
               ['Was sind die wichtigsten Fakten über {thing}?', 'Schreibe eine kurze Geschichte über {thing}.', 'Welche Vorteile und Nachteile haben {thing}? Antworte in einer Liste.', 'Erkläre {thing} in einfachen Worten.', 'Schreibe eine höfliche E-Mail an meinen Chef. Es geht um {thing}.', 'Wie hat sich die Bedeutung von {thing} im Laufe der Geschichte verändert?', 'Gib mir einen Plan für eine Unterrichtsstunde über {thing}.']),
    'Spanish': (split('las bicicletas; los volcanes; el té; el corazón; los puentes; las abejas; el dinero; el sueño; el vidrio; los trenes; el pan; los tiburones; los bosques; los relojes; los terremotos; el queso; las ballenas; las baterías; el ajedrez; los desiertos; la lluvia; los castillos; la música; las vacunas'),
                ['Explica {thing} de forma sencilla.', 'Escribe un cuento breve sobre {thing}.', 'Dame cinco datos curiosos sobre {thing}.', '¿Qué ventajas y desventajas tienen {thing}?', 'Escribe un correo formal a mi profesora sobre {thing}.', '¿Cómo ha cambiado la historia de {thing}?', 'Prepara un examen de cinco preguntas sobre {thing} con respuestas.']),
    'French': (split('les vélos; les volcans; le thé; le cœur; les ponts; les abeilles; l\'argent; le sommeil; le verre; les trains; le pain; les requins; les forêts; les horloges; les séismes; le fromage; les baleines; les piles; les échecs; les déserts; la pluie; les châteaux; la musique; les vaccins'),
               ['Explique simplement {thing}.', 'Écris une courte histoire sur {thing}.', 'Donne-moi cinq faits étonnants sur {thing}.', 'Quels sont les avantages et les inconvénients : {thing} ?', 'Écris une lettre polie à mon voisin au sujet de {thing}.', 'Résume l\'histoire de {thing} en dix phrases.', 'Propose un plan d\'exposé sur {thing}.']),
    'Italian': (split('le biciclette; i vulcani; il tè; il cuore; i ponti; le api; il denaro; il sonno; il vetro; i treni; il pane; gli squali; i boschi; gli orologi; i terremoti; il formaggio; le balene; le batterie; gli scacchi; i deserti; la pioggia; i castelli; la musica; i vaccini'),
                ['Spiega in modo semplice {thing}.', 'Scrivi una breve storia su {thing}.', 'Dammi cinque curiosità su {thing}.', 'Quali sono i vantaggi e gli svantaggi: {thing}?', 'Scrivi una lettera gentile al mio vicino a proposito di {thing}.', 'Racconta la storia di {thing} in dieci frasi.', 'Prepara cinque domande con risposta su {thing}.']),
    'Portuguese': (split('as bicicletas; os vulcões; o chá; o coração; as pontes; as abelhas; o dinheiro; o sono; o vidro; os trens; o pão; os tubarões; as florestas; os relógios; os terremotos; o queijo; as baleias; as baterias; o xadrez; os desertos; a chuva; os castelos; a música; as vacinas'),
                   ['Explique {thing} de forma simples.', 'Escreva uma história curta sobre {thing}.', 'Diga cinco fatos curiosos sobre {thing}.', 'Quais são as vantagens e desvantagens: {thing}?', 'Escreva um e-mail formal ao meu chefe sobre {thing}.', 'Resuma a história de {thing}.']),
    'Chinese': (split('自行车; 火山; 茶; 心脏; 桥梁; 蜜蜂; 金钱; 睡眠; 玻璃; 火车; 面包; 鲨鱼; 森林; 钟表; 地震; 奶酪; 鲸鱼; 电池; 围棋; 沙漠; 雨; 城堡; 音乐; 疫苗'),
                ['请用简单的话解释{thing}。', '写一个关于{thing}的短故事。', '告诉我五个关于{thing}的有趣事实。', '{thing}有哪些优点和缺点？', '写一封关于{thing}的正式邮件给我的老板。', '总结{thing}的历史。', '出五道关于{thing}的题目并给出答案。']),
    'Japanese': (split('自転車; 火山; お茶; 心臓; 橋; 蜂; お金; 睡眠; ガラス; 電車; パン; サメ; 森; 時計; 地震; チーズ; クジラ; 電池; 将棋; 砂漠; 雨; 城; 音楽; ワクチン'),
                 ['{thing}について簡単に説明してください。', '{thing}についての短い物語を書いてください。', '{thing}に関する面白い事実を五つ教えてください。', '{thing}の長所と短所は何ですか。', '{thing}の歴史をまとめてください。', '{thing}について上司に丁寧なメールを書いてください。']),
    'Russian': (split('велосипеды; вулканы; чай; сердце; мосты; пчёлы; деньги; сон; стекло; поезда; хлеб; акулы; леса; часы; землетрясения; сыр; киты; батареи; шахматы; пустыни; дождь; замки; музыка; прививки'),
                ['Объясни простыми словами тему: {thing}.', 'Напиши короткий рассказ на тему: {thing}.', 'Назови пять интересных фактов на тему: {thing}.', 'Какие есть плюсы и минусы? Тема: {thing}.', 'Напиши вежливое письмо соседу. Тема: {thing}.', 'Кратко расскажи историю. Тема: {thing}.'])}


def request(g):
    if g.random() < 0.4:
        language = g.choice(list(OTHERS))
        things, patterns = OTHERS[language]
        thing = g.choice(things)
        return language, thing, g.choice(patterns).format(thing=thing)
    pattern = g.choice(ENGLISH)
    thing, place, code, matter = g.choice(THINGS), g.choice(PLACES), g.choice(CODES), g.choice(MATTERS)
    fill = dict(thing=thing, thing2=g.choice(THINGS), place=place, place2=g.choice(PLACES), person=g.choice(PEOPLE), matter=matter, code=code, code2=g.choice(CODES), program=g.choice(PROGRAMS),
                table=g.choice(TABLES), ask=g.choice(ASKS), worry=g.choice(WORRIES), language=g.choice(list(OTHERS)), n1=g.randint(2, 19), n2=g.randint(20, 400), n3=g.randint(5, 90), small=g.randint(3, 9))
    source = next((fill[name] for name in ('thing', 'place', 'program', 'worry', 'table', 'matter') if '{' + name + '}' in pattern), f'numbers {fill["n1"]}')
    return 'English', source, pattern.format(**fill)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('out')
    parser.add_argument('--seconds', type=float, default=2700)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--answer', type=int, default=256)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float16 if device == 'mps' else torch.float32).to(device).eval()
    end, g, rows, seen, start = tokenizer.convert_tokens_to_ids('<|im_end|>'), random.Random(args.seed), [], set(), time.time()
    while time.time() - start < args.seconds:
        part = []
        while len(part) < args.batch:
            language, source, text = request(g)
            if text not in seen:
                seen.add(text)
                part.append((language, source, text))
        texts = [tokenizer.apply_chat_template([dict(role='user', content=text)], tokenize=False, add_generation_prompt=True, enable_thinking=False) for *_, text in part]
        x = tokenizer(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=args.answer, eos_token_id=end, pad_token_id=tokenizer.pad_token_id, do_sample=False, temperature=None, top_p=None, top_k=None)
        for (language, source, _), row, mask, new in zip(part, x.input_ids, x.attention_mask, y[:, x.input_ids.shape[1]:].tolist()):
            rows.append(dict(task=language, source=source, prompt=row[mask.bool()].tolist(), output=new[:new.index(end) + 1] if end in new else new))
        with open(args.out, 'w') as file:
            json.dump(rows, file)
        print(len(rows), 'texts', sum(len(row['output']) for row in rows), 'tokens', round(time.time() - start), 's', flush=True)


if __name__ == '__main__':
    main()

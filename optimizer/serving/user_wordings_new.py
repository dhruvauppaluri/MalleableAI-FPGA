"""Wordings, names and notes of the 18 'new' users of user_sessions.py: strangers to every train, dev and final user. Constants only.

Nothing here is shared with user_wordings.py (tests/test_user_sessions.py checks it). The pools have the names of the old ones.
"""
# ---- where the code and the notes come from --------------------------------------------------------------------------
_FW = '/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14'
_MF = '/Library/ManagedFrameworks/Python/Python3.framework/Versions/3.12/lib/python3.12/site-packages'
_BREW = '/opt/homebrew/lib/python3.15/site-packages'
_CLT = '/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/lib/python3.9/site-packages'
# (label, root, top-level names): 'site' roots are site-packages, 'std' a standard library
SOURCES = (
    ('site', _FW + '/site-packages', ('PIL', 'matplotlib', 'fontTools', 'dateutil', 'bleak', 'cocotb', 'psutil', 'pyparsing', 'serial',
                                      'tabulate', 'websockets', 'contourpy', 'pynput', 'flatbuffers')),
    ('std', _FW, ('fractions', 'compression')),
    ('site', _BREW, ('z3',)),
    ('site', _MF, ('cffi', 'pycparser', 'pyflakes', 'pathspec', 'platformdirs', 'virtualenv', 'isort', 'black', 'asn1crypto',
                   'requests', 'urllib3', 'charset_normalizer')),
    ('site', _CLT, ('altgraph', 'macholib')),
)
NAMES = dict(pil='Pillow', fonttools='fontTools', dateutil='dateutil', serial='pyserial')

# documents installed by Homebrew: group -> pattern below its Cellar
CELLAR = '/opt/homebrew/Cellar'
DOCS = {
    'doc:jpeg-design': 'jpeg-turbo/*/share/doc/libjpeg-turbo/structure.txt',
    'doc:screen-layout': 'xorgproto/*/share/doc/xorgproto/randrproto.txt',
    'doc:tiff-jpeg-note': 'libtiff/*/share/doc/*/manual/_sources/specification/technote2.rst.txt',
    'doc:tiff-guide': 'libtiff/*/share/doc/*/manual/_sources/libtiff.rst.txt',
    'doc:audio-faq': 'libsndfile/*/share/doc/libsndfile/FAQ.md',
    'doc:cpp-modules': 'cmake/*/share/cmake/Help/manual/cmake-cxxmodules.7.rst',
    'doc:ogg-format': 'libogg/*/share/doc/ogg/html/rfc3533.txt',
}

# documents that are partly a protocol reference: only the passages that open like this explain something
DOC_KEEP = {
    'doc:screen-layout': ("Rather than further delaying", 'In this picture, the screen', 'Rotation and reflection',
                          'Screen size changes update', 'Clients MAY select', 'Properties are used for output'),
}

# short study notes written by hand for this part
NOTES = {
    'note:sleep-memory': [
        'Sleep does more for memory than keeping the day safe from new interference. During deep slow-wave sleep the hippocampus replays patterns that were active while something was learned, and this replay is thought to help the cortex absorb them into what it already knows. People who sleep after studying word pairs usually recall more of them the next morning than people who stayed awake for the same number of hours. The size of the benefit varies a lot between studies, and it is smaller in older adults.',
        'Skill learning behaves a little differently from learning facts. Practising a finger tapping sequence in the evening often leads to faster and more accurate performance after a night of sleep, with no further practice. Some researchers have linked the gain to sleep spindles, short bursts of activity seen in lighter stages of sleep. Others argue that part of the apparent improvement is simply recovery from tiredness at the end of the training session, which is why careful designs compare groups at the same time of day.',
        'Losing sleep before learning is as costly as losing it afterwards. After a night without rest the hippocampus responds less when new material is presented, and later recognition is poorer. A nap of an hour or so can restore some of this capacity. The effect is one reason why revising through the night before an examination tends to be a bad bargain: the extra hours buy more exposure but a weaker ability to store what was seen.',
        'Targeted memory reactivation is an experimental technique in which a sound or a smell that accompanied learning is presented again during deep sleep, quietly enough not to wake the sleeper. Items that were cued are often remembered slightly better than items that were not. The result is interesting because it suggests that replay can be nudged from outside. It does not show that anyone can learn wholly new information, such as a language, by playing recordings overnight.',
        'Most findings about sleep and memory come from short laboratory studies with young volunteers, and the tasks are narrow. Whether the same effects matter for months of ordinary study is harder to say. Long term sleep restriction is difficult to study ethically, and people who sleep badly often differ in health, stress and income as well. A cautious reading is that regular sleep supports learning, without promising any particular gain in marks from one extra hour.',
    ],
    'note:salt-trade': [
        'In medieval Europe salt was less a seasoning than a means of keeping food through the winter. Meat, butter and above all fish had to be preserved, and the fisheries of the North Sea and the Baltic consumed enormous quantities. Production was uneven. Coasts with strong summer sun could evaporate sea water cheaply, while colder places had to boil brine from inland springs over wood or peat, which made fuel supply as important as the salt itself.',
        'Lueneburg, south of Hamburg, sat on a strong brine spring and became one of the richest towns of the north. Its salt travelled to Lubeck, where it was shipped across the Baltic to the herring fisheries off southern Sweden. The route tied together producer, carrier and consumer, and it helped the towns of the Hanseatic League to prosper. The price of the town boiling so much brine was paid by the surrounding woodland, which was cut back for fuel over generations.',
        'Later in the Middle Ages western bay salt began to compete with the boiled product. It came mainly from the Bay of Bourgneuf on the Atlantic coast of France, where sun and wind did most of the work. It was cheaper but dirtier, and some buyers thought it spoiled the taste of fish. Dutch and other shippers carried it north in bulk. Its success shows how a fall in the cost of transport can outweigh a difference in quality.',
        'Rulers noticed that salt was something nobody could do without and taxed it accordingly. In France the gabelle became notorious because rates differed sharply between regions, so that salt smuggled from a lightly taxed province into a heavily taxed one could earn a good profit. Venice took another path and used a salt monopoly to support its shipping, requiring returning merchants to carry salt and paying them well for doing so.',
        'It is often repeated that Roman soldiers were paid in salt and that the word salary proves it. The evidence for this is weak. The Latin word does derive from the word for salt, but no ancient source clearly describes wages handed out as salt. The story is a useful warning for anyone writing about the medieval trade as well, because a neat etymology or a single striking anecdote can travel much further than the accounts that would support it.',
    ],
    'note:bread-staling': [
        'Bread goes stale mainly because of starch, and only partly because it dries out. In the oven, starch granules absorb water and swell, and their ordered structure is largely lost. As the loaf cools and sits, the long branched molecules slowly line up again into crystals, a process called retrogradation. The crumb becomes firmer and more crumbly even when the loaf is sealed so that hardly any moisture can leave it.',
        'Temperature has a surprising effect on the speed of staling. Starch recrystallises fastest a few degrees above freezing, so a loaf kept in the refrigerator firms up more quickly than one left on the counter, although it grows mould more slowly. Freezing stops the process almost completely because the water can no longer move. This is why bakers advise slicing bread and freezing whatever will not be eaten within a day or two.',
        'Warming a stale loaf can reverse much of the firmness for a while. Heating above roughly sixty degrees melts the starch crystals that formed during storage and lets the crumb turn soft again. The recovery is short lived, since the molecules begin to line up once more as the bread cools, and each cycle drives off a little more water. A reheated loaf is therefore best eaten straight away, while it is still warm.',
        'Ingredients that hold water or interfere with crystal formation slow staling. Fats, some sugars and emulsifiers all help, which is one reason an enriched dough keeps soft longer than a plain one. Industrial bakers also add enzymes that trim the starch chains so that they pack less easily. Sourdough tends to keep well too, probably through a mix of acidity and compounds produced by the bacteria, though the contribution of each is still debated.',
        'The crust stales in the opposite direction from the crumb. Fresh from the oven it is dry and glassy, and water migrating outward from the moist interior turns it leathery within hours, especially inside a plastic bag. A paper bag keeps the crust crisp for longer but lets the loaf dry faster. There is no wrapping that protects both, so the choice depends on which of the two qualities the eater minds losing more.',
    ],
    'note:coral-bleaching': [
        'Reef building corals live in partnership with single celled algae that sit inside their tissue. The algae photosynthesise and pass much of the sugar they make to the coral, which supplies them with shelter and nutrients in return. When the water stays unusually warm the partnership breaks down and the coral expels the algae or loses their pigment. The white limestone skeleton then shows through the clear tissue, which is what is meant by bleaching.',
        'A bleached coral is not yet dead. It can still catch food with its tentacles, and if the water cools within a few weeks it may take up algae again and recover. Recovery is not free, however. Colonies that survive often grow more slowly, produce fewer eggs and fall ill more easily for a year or more. When severe heat returns before they have regained their strength, mortality can be far higher than during the first event.',
        'Scientists forecast bleaching with a measure that adds up both the size and the length of a heat episode, counted in degree heating weeks from satellite readings of the sea surface. Modest values are associated with widespread bleaching and high values with death of many colonies. The measure works well over large areas but poorly for a single reef, because shading, currents, depth and the history of each colony all change how much stress is actually felt.',
        'Some corals cope with heat better than others. Massive boulder shaped species usually survive events that kill branching ones, and certain strains of algae tolerate warmth better, at some cost to growth. These differences have prompted experiments in breeding hardier corals and moving them to damaged sites. Such work may protect particular reefs, but the area involved is tiny compared with what is affected, and it does not remove the underlying warming.',
        'Local pressures matter alongside the temperature of the ocean. Run off carrying sediment and fertiliser, overfishing of the animals that graze seaweed, and damage from anchors all make it harder for a reef to rebuild after a bad summer. Managing these cannot prevent a marine heatwave. It can improve the odds that young corals find clean rock to settle on afterwards, which is why many plans combine local protection with calls to cut emissions.',
    ],
    'note:antibiotic-resistance': [
        'Resistance to antibiotics is a plain case of natural selection running fast. A large population of bacteria already contains rare cells that happen to survive a given drug, or it acquires genes for survival from elsewhere. When the drug kills the susceptible majority, the survivors have room and food to multiply. The antibiotic does not teach bacteria anything. It changes which of them leave descendants.',
        'Bacteria do not have to wait for their own mutations. They pass genes to one another on small rings of DNA called plasmids, sometimes across species, so that a defence which arose in a harmless organism can turn up in a dangerous one. A single plasmid may carry resistance to several unrelated drugs, which means that using any one of them can keep the whole set in circulation. Hospitals watch for such plasmids closely.',
        'The advice to finish every course has become more nuanced. Stopping early can be harmful for infections such as tuberculosis, where long treatment with several drugs is essential. For a number of common infections, trials have found that shorter courses work as well as longer ones and expose the body to less drug. The sensible message is to follow the prescriber, and for prescribers to choose the shortest course the evidence supports.',
        'Much antibiotic use happens outside human medicine, particularly in livestock and fish farming. Routine dosing of healthy animals creates a large pool in which resistant strains can be selected, and they may reach people through food, water or contact. Several countries have banned the use of antibiotics to speed growth. Measuring how much this contributes to disease in humans is difficult, because genes move along many routes that are hard to trace.',
        'New antibiotics are scarce partly for economic reasons. A valuable new drug is ideally held in reserve and used rarely, which makes it a poor earner for the company that developed it. Some governments have experimented with paying a fixed yearly fee for access, regardless of the number of doses sold. Such schemes aim to reward the existence of a working drug rather than its consumption, though it is too early to know how much new research they will produce.',
    ],
    'note:ice-cores': [
        'An ice core is a cylinder drilled from a glacier or an ice sheet, and it records the snow of past years in order of arrival. Near the surface the annual layers can often be counted by eye or by their chemistry, much like rings in a tree. Deeper down the weight above squeezes each year into a thinner band, and dating must rely on models of how ice flows, checked against layers of ash from eruptions whose age is known.',
        'The air trapped between snow crystals is what makes polar ice so unusual as an archive. As the snow is buried it turns to ice and the pores close into bubbles, which hold samples of the old atmosphere that can be measured directly. Cores from Antarctica show carbon dioxide and methane rising and falling with the ice ages over hundreds of thousands of years, and show that recent levels lie far outside that range.',
        'Temperature is not measured directly but inferred. Water molecules containing heavier forms of oxygen or hydrogen condense more readily than light ones, so the mix that reaches the pole depends on how cold the journey was. The ratio in each layer therefore serves as a thermometer. It is an imperfect one, because changes in the source of the moisture or in the season when snow falls can also shift the signal.',
        'The gas in a bubble is younger than the ice around it. Air can circulate through the loose snow for decades or even thousands of years before the pores finally seal, depending on how quickly snow piles up. Comparing when temperature and carbon dioxide changed therefore requires a correction for this gap. Early estimates of which moved first at the end of ice ages have been revised as the corrections improved.',
        'Mountain glaciers in the tropics and mid latitudes hold shorter but valuable records, including dust, soot and pollution from nearby human activity. Lead in Alpine and Greenland ice, for example, rises with ancient mining and with the use of leaded petrol. Many of these mountain archives are now melting from the top, which lets water percolate downward and blur the layers, so researchers have been drilling and storing cores while the record is still readable.',
    ],
    'note:canal-locks': [
        'A canal lock solves a simple problem with no machinery beyond gates and small sluices. A boat that must climb enters a chamber at the lower level, the gates behind it are shut, and water is let in from the upper reach until the two surfaces match. The upper gates then open with little effort. Because gravity does the lifting, the energy used is the potential energy of the water that runs downhill at every passage.',
        'The mitre gate, a pair of leaves that meet in a shallow V pointing upstream, is often credited to engineers working in Italy in the fifteenth century. Its virtue is that the pressure of the higher water pushes the two leaves harder against each other, so the seal improves as the load grows. The same pressure makes it impossible to open them until the levels are equal, which protects a careless crew from their own haste.',
        'The hidden difficulty of a canal is not the locks but the water they use. Each time a boat passes, roughly a chamber full moves down the hill and does not come back. A summit level therefore needs reservoirs, feeder streams or pumps. Many canals that were sound as structures closed for days in dry summers, and some builders reduced the loss with side ponds that save part of each chamber for the next filling.',
        'Where a canal had to climb steeply, engineers sometimes joined locks into a staircase, with the top gate of one serving as the bottom gate of the next. This saves masonry and space but makes boats wait, because traffic cannot easily pass in opposite directions partway up. Some later schemes replaced flights of locks with lifts or inclined planes that carried the boat in a tank of water, at the price of far more complicated maintenance.',
        'Judged only by speed, canals look like a poor technology that railways quickly swept aside. For bulk goods such as coal and stone the comparison was less one sided, since a single horse could draw on water many times the load it could pull on a road. The decline owed as much to ownership, narrow gauges of lock that differed between companies and neglected maintenance as to any limit of the idea itself.',
    ],
}

# ---- asks of a talk outside the thread, follow-ups that react to nothing ---------------------------------------------
CODE_FIRST = [
    'Stumbled on this while grepping. Whats it for?',
    'Mind sanity-checking the logic below? Something smells off to me.',
    'I have to present this function at standup. Give me the gist.',
    'Port this to a plain script I can run by hand.',
    'where does this fall over if two of the inputs are identical',
    'My profiler keeps pointing here. Any cheap wins?',
    'Could a linter complain about anything in this? List it.',
    'How would you mock out the parts of this that touch the outside world?',
    'Write the commit message you would use if I added this today.',
    'Paste below. I only care whether it can raise, and what.',
    'Sketch how this would look in Rust, just for my curiosity.',
    'Which names in here would confuse a newcomer?',
    'Turn the body into pseudocode my non-programmer boss can follow.',
    'Do you see any recursion depth or stack trouble hiding here?',
    'got handed this five minutes ago, orient me',
    'Draw the data flow as ASCII art, nothing else.',
    'Would a match statement improve any of this?',
]
CODE_FOLLOW = [
    'and on an empty dict, what comes out?',
    'cool, inline that for me',
    'Which of those would you actually merge?',
    'Show only the lines you touched.',
    'Does the order of those checks matter at all?',
    'ok but my CI runs on 3.10, still fine?',
    'Make that a generator expression if it reads better, otherwise say no.',
    'How would I feature-flag it?',
    'what about reentrancy, say from a signal handler',
    'Can the caller tell the two failure cases apart?',
    'Give me a docstring with one doctest in it.',
    'hmm and if someone passes bytes instead of str',
    'Cut your answer to the diff only.',
    'Where would a race sneak in?',
    'Is that change backwards compatible for existing callers?',
    'Name a simpler design, even if it does less.',
    'What would you assert at the end to catch regressions?',
    'now pretend the input is ten gigabytes',
    'Why not just a dataclass here?',
    'Spell out the branch that handles the odd case.',
    'could that be a guard clause at the top instead',
    'Run me through one concrete call, value by value.',
    'Drop the clever bit and write it the boring way.',
    'What log line would you want at 3am when it breaks?',
    'Is any of it dead code?',
    'Would functools help anywhere?',
    'fine, but keep the public names as they were',
    'How big a test fixture do I need for that?',
    'what did we trade away with that change',
    'Any platform where a path separator bites us?',
    'Suppose it gets called in a tight loop, then what?',
    'Add a deprecation warning for the old way.',
    'Which part would you leave alone for now?',
    'does that keep the original traceback',
    'Make the two halves testable on their own.',
    'Would you accept that in review yourself? Why or why not?',
]
RESEARCH_FIRST = [
    'Boil this down for someone who has ninety seconds.',
    'Which single fact here is doing the most work?',
    'Turn the passage into flashcards, question on one side.',
    'Mark every hedge word and say whether it is earned.',
    'What would the opposite position look like, argued well?',
    'Where would a historian and an engineer read this differently?',
    'I need a plain list of the mechanisms mentioned.',
    'What is left unexplained after the last sentence?',
    'sketch this as a cause-and-effect diagram in text',
    'Draft a footnote that records what is uncertain here.',
    'Give me a title and a one-sentence standfirst.',
    'Which words would a lay reader trip over? Gloss them.',
    'Is there a number here I should double check before repeating it?',
    'How do passage A and passage B frame the problem differently?',
    'Stitch A and B into one paragraph without repeating anything.',
    'Passage A or passage B: which would you hand a newcomer first?',
    'List what A takes for granted that B spells out.',
    'Find one claim in A that B makes more or less likely.',
    'Both passages simplify something. What, in each case?',
]
RESEARCH_FOLLOW = [
    'Now say that without the word significant or any cousin of it.',
    'Which bit of that is your own gloss rather than the source?',
    'Give me the version a sceptical editor would let through.',
    'Put dates or quantities on it wherever the text allows.',
    'what would I search for to verify the second point',
    'Cut it to three lines.',
    'Order those from best supported to shakiest.',
    'Explain the mechanism once more, slower.',
    'Is there a field where people would disagree with that?',
    'Turn that into a two-column comparison.',
    'What example from daily life would carry the idea?',
    'Flag anything you stated more firmly than the text does.',
    'how would an examiner push back on that',
    'Recast the whole thing in the past tense.',
    'What did you leave out, and was it on purpose?',
    'Phrase it as an open research question.',
    'Suppose the main figure is off by half. Does the story survive?',
    'Give me a sentence I can say out loud without notes.',
    'Which two points should be merged?',
    'A reader will ask why this matters. Answer in two sentences.',
    'Make the wording more modest.',
    'Add the caveat you would insist on.',
    'Could you tabulate that by cause, effect and confidence?',
    'What follow-up reading would fill the biggest hole?',
]
CHAT_FIRST = [
    'So my flatmate will not shut up about {topic}. What is the appeal, really?',
    'Rainy Sunday, curious about {topic}. Where would you point me?',
    'Do I need any talent for {topic}, or just stubbornness?',
    'Sell me on {topic} in the style of a market trader.',
    'What goes wrong in a first attempt at {topic}?',
    'gimme a nerdy bit of trivia on {topic}',
    'Could {topic} work for someone with a dodgy back?',
    'I signed up for a taster session in {topic}. What should I wear or bring?',
    'How much patience does {topic} demand, truthfully?',
    'Name the jargon around {topic} and translate it.',
    'Is there etiquette in {topic} that beginners break without knowing?',
    'What would a day trip built around {topic} include?',
    'My dad used to do {topic}. Help me ask him good questions about it.',
    'Design a friendly challenge involving {topic} for four friends.',
    'what is the most underrated thing about {topic}',
    'Which season suits {topic} best and why?',
    'If {topic} were a person, describe them.',
    'I gave up on {topic} years ago. Worth another go?',
    'How do clubs for {topic} usually run a newcomers night?',
    'Give me a limerick about {topic}, the cheesier the better.',
    'Where is the line between enjoying {topic} and obsessing over it?',
    'What can a ten minute go at {topic} look like on a lunch break?',
    'Rank three ways into {topic} by how much fuss they involve.',
    'Talk me out of buying fancy kit for {topic}.',
    'What question about {topic} do insiders argue over endlessly?',
    'Would {topic} make a decent first date? Explain your reasoning.',
    'Write the opening line of a diary kept by a {topic} enthusiast.',
    'Could kids of about seven join in with {topic}?',
    'What did people get up to with {topic} a century ago?',
    'How would I know {topic} is just not for me?',
]
CHAT_FOLLOW = [
    'ha, fair enough. what next?',
    'which of those is the laziest option',
    'Could I manage that with a toddler around?',
    'say more about the second bit',
    'What would that look like on a Tuesday night?',
    'and if the weather is rubbish?',
    'Who should I not listen to about this?',
    'Trim it to what fits on a sticky note.',
    'would my knees forgive me',
    'Any chance of doing it for under a tenner?',
    'Give me the grumpy version of that advice.',
    'how do people even find the time',
    'What is the bit nobody warns you about?',
    'OK swap the order, hardest first. Sensible or not?',
    'Is that something to try solo or with company?',
    'I am easily bored. Adjust for that.',
    'what would a purist say about your suggestion',
    'Put it as a dare.',
    'How soon would I notice anything?',
    'Make it sound less like homework.',
    'my sister will mock me. ammunition please',
    'Which single thing should I borrow rather than buy?',
    'does it get dull after a while',
    'What would you skip entirely?',
    'Give me a backup for when motivation dies.',
    'Any way to fold that into my commute?',
    'So what does success look like, roughly?',
    'now as a voice message to my mate',
    'What if I am rubbish at it for ages?',
    'Where do folks usually go wrong after the honeymoon phase?',
    'Could you pick for me? No options.',
    'how would I explain the fuss to my gran',
    'What tiny reward would suit each step?',
    'Is there a quieter way of going about it?',
]
SPANISH_FIRST = [
    'Me ha picado el gusanillo de {topic_es}. ¿Por dónde tiro?',
    'A ver, sin rodeos: ¿merece la pena {topic_es}?',
    'Mi vecino no habla de otra cosa que de {topic_es}. ¿Qué tiene de especial?',
    'Ponme al día sobre {topic_es} en cinco líneas.',
    '¿Se puede disfrutar de {topic_es} viviendo en un piso enano?',
    'Invéntate una rima tonta sobre {topic_es}, que me quiero reír.',
    '¿Qué pinta tiene la primera clase de {topic_es}?',
    'Tengo los domingos libres y pienso en {topic_es}. Oriéntame un poco.',
    '¿Qué metedura de pata hace todo novato en {topic_es}?',
    'Quiero regalar a mi padre algo relacionado con {topic_es}. ¿Alguna idea?',
    '¿Hace falta estar en forma para {topic_es}?',
    'Cuéntame una anécdota o curiosidad de {topic_es}.',
    '¿Cómo convenzo a una amiga de probar {topic_es} conmigo?',
    '¿Qué vocabulario raro se usa en {topic_es}?',
    'Plantéame un reto de una semana con {topic_es}.',
    'Llevo años sin tocar {topic_es}. ¿Cómo retomo sin frustrarme?',
    '¿Cuánto hay de moda pasajera en {topic_es}?',
    'Si te pido un consejo honesto sobre {topic_es}, ¿cuál me das?',
]
SPANISH_FOLLOW = [
    'Vale, pero en cristiano, ¿qué hago primero?',
    '¿No hay un camino más vago?',
    'Ajá. ¿Y con lluvia qué?',
    '¿Eso lo puedo hacer con los críos delante?',
    'Dímelo como si fueras mi colega del bar.',
    '¿Cuánto tardaré en notar algo?',
    'Quédate solo con lo imprescindible.',
    '¿Qué me compro y qué me prestan?',
    'No sé yo... ¿seguro que no me canso?',
    '¿Y eso qué significa exactamente?',
    'Ordénalo de más fácil a más difícil.',
    '¿Hay truco para acordarme de hacerlo?',
    'Ahora en plan mensaje de wasap, porfa.',
    '¿Me lo estás vendiendo demasiado bonito?',
    '¿Qué pasa si me salto una semana entera?',
    'Venga, elige tú por mí.',
]

# (standing instruction, main kinds it suits, the same in Spanish)
STYLES = [
    ('Lead with the verdict, explanations after.', ('coder', 'researcher', 'chatter'), 'Primero la conclusión y luego el porqué.'),
    ('British spelling, please.', ('researcher', 'chatter'), 'Contesta en español de España, por favor.'),
    ('We run Debian servers, assume that.', ('coder',), 'Recuerda que trabajo con servidores Linux.'),
    ('If you are guessing, say you are guessing.', ('coder', 'researcher', 'chatter'), 'Si no estás seguro, dilo.'),
    ('One screenful at most.', ('coder', 'researcher', 'chatter'), 'Que quepa en una pantalla.'),
    ('I dislike emojis, leave them out.', ('researcher', 'chatter'), 'Sin emoticonos, gracias.'),
    ('Snake case and four spaces, always.', ('coder',), 'Los nombres del código, en inglés.'),
    ('Numbers in SI units with the imperial in brackets if relevant.', ('researcher',), 'Las medidas, en sistema métrico.'),
    ('Treat me as a clever outsider to the field.', ('researcher', 'chatter'), 'Háblame como a alguien listo pero novato.'),
    ('Skip the recap of my question.', ('coder', 'researcher', 'chatter'), 'No repitas mi pregunta antes de contestar.'),
    ('No third-party packages unless I say so.', ('coder',), 'Nada de dependencias nuevas.'),
    ('A bit of dry humour is welcome.', ('chatter',), 'Puedes bromear un poco.'),
    ('End with the one thing you are least sure of.', ('coder', 'researcher'), 'Acaba con tu mayor duda.'),
    ('Dyslexic reader here, short lines help.', ('coder', 'researcher', 'chatter'), 'Frases cortas, que soy disléxico.'),
]

# ---- the thread of a coder -------------------------------------------------------------------------------------------
CODE_STAGE = dict(
    understand=[
        'First job is just reading it. Walk me through.',
        'I keep bouncing off this one. What is its purpose?',
        'Narrate it like a story: what enters, what happens, what leaves.',
        'Where does the real decision get made in here?',
        'What would break elsewhere if this vanished?',
        'annotate the confusing lines for me.',
        'Tell me the contract it promises its callers.',
        'Which of these variables actually carry state?',
    ],
    bug=[
        'A ticket says it misbehaves sometimes. What would you suspect?',
        'Poke holes in it. What input makes it lie?',
        'Hunt for a boundary mistake, please.',
        'Our logs end right about here. Theories?',
        'there is a gremlin in this somewhere, help me flush it out.',
        'Could stale data ever leak through this?',
        'Walk the unhappy path and tell me where it goes wrong.',
        'What would a fuzzer find first?',
    ],
    change=[
        'Time to edit. Propose a minimal patch.',
        'I want this half as long without losing behaviour.',
        'Give it a dry-run switch and print the result.',
        'Pull the decision logic apart from the side effects.',
        'Make it accept any iterable and post the revised function.',
        'modernise it, f-strings and all.',
        'Harden it against junk input and send it back whole.',
        'Restructure so a new case can be added in one place.',
    ],
    test=[
        'Time for tests. Cover the nasty corners.',
        'Which three tests would buy the most confidence?',
        'Write a failing test that pins down the suspected flaw.',
        'give me fixtures plus tests, ready to drop in.',
        'How would you test it without touching disk or network?',
        'Outline a test plan before writing any code.',
        'Turn the edge cases into a parametrize list.',
    ],
    document=[
        'Now the words: a docstring a stranger could use.',
        'Write a short note for the changelog about this piece.',
        'Comment the why, not the what.',
        'Explain it for the onboarding page, in a paragraph.',
        'document the gotchas honestly.',
        'Give me a usage example with its expected output.',
    ],
    revisit=[
        'Circling back before the merge. Any second thoughts?',
        'Sleeping on it did not help, look once more.',
        'What is the one thing still bugging you about this?',
        'Score it out of ten and justify the missing points.',
        'final skim before I hit the button.',
        'Would you ship this on a Friday afternoon?',
    ],
)
CODE_GOALS = [
    'squashing a memory leak that shows up after a few days', 'getting a flaky integration test to behave',
    'replacing a homegrown helper with something maintainable', 'shipping a customer fix without a big rewrite',
    'making the batch import survive bad rows', 'auditing it before we open source the repo',
    'shaving seconds off every deploy', 'teaching myself the internals so I can own them',
    'porting the whole thing into our monorepo', 'fixing what the last security scan moaned about',
    'getting the error reports to say something useful', 'preparing a demo that must not crash',
]
CODE_FACTS = [
    'Production is pinned to old pins and I cannot bump them.', 'I inherited it from someone who left.',
    'Downtime costs us real money.', 'The style guide bans clever one-liners.',
    'Our test suite already takes twenty minutes.', 'It gets called thousands of times a second.',
    'Management wants it by sprint end.', 'Windows users are a thing for us, sadly.',
    'There is no staging environment.', 'I am the only maintainer this month.',
]
CODE_OPEN = [
    'Kicking off {project} this morning. We depend on {package} and I am {goal}.',
    'Ticket for {project} landed on my desk: {goal}. Relevant code is from {package}.',
    'I have been voluntold to look after {project}; first mission is {goal}, deep in {package}.',
    'Pairing session for {project}: we are {goal}, and the trail leads into {package}.',
    'Bit of background: {project}, built on {package}, and my task is {goal}.',
    'New repo for me, {project}. Am {goal}. Lots of {package} in it.',
]
CODE_BACK = [
    '{project} strikes back.', 'Resuming the {project} saga.', 'Coffee refilled, {project} open.', 'Second helping of {project}.',
    'Quick return visit for {project}.', 'Dug further into {project}.', 'The next {project} file is up.', 'Me and {project} again.',
    '{project}, part whatever.', 'Found another corner of {project}.',
]

# ---- the thread of a researcher ---------------------------------------------------------------------------------------
RESEARCH_DOCS = [
    'my magazine feature', 'our policy submission', 'the museum panel text', 'the podcast script', 'the newsletter essay',
    'my evening class handout', 'the chapter for the edited volume', 'our website explainer', 'the conference workshop', 'the trustees paper',
]
RESEARCH_FACTS = [
    'Readers will be adults with no background in it.', 'Space is tight, about eight hundred words.',
    'My editor hates passive sentences.', 'Anything I cannot source gets cut.', 'I am no specialist myself.',
    'It will be read by people who have a stake in the answer.', 'The first draft came out far too breathless.',
    'There will be questions from the floor.', 'It needs to still be true in a few years.',
]
RESEARCH_OPEN = [
    'Starting {doc} today. {person} signs it off and wants it {day}.',
    'I owe {person} {doc} {day} and have nothing but sources so far.',
    'Project for this stretch: {doc}. Editor is {person}, handover {day}.',
    '{person} has roped me into writing {doc}; it is wanted {day}.',
    'The task is {doc}, {person} will read it first, and it leaves my hands {day}.',
    'Commissioned by {person}: {doc}, to be delivered {day}.',
]
RESEARCH_BACK = [
    'Another chunk for {doc}.', 'Carrying on with {doc}.', '{person} read my notes, so onwards with {doc}.',
    'Found more for {doc}.', 'Next source on the desk.', 'Reminder to myself, {doc} is wanted {day}.', 'Resuming work on {doc}.',
    'A fresh excerpt to feed into {doc}.', 'Today on {doc}:', 'One more for the pile that {person} will never see.',
]
RESEARCH_STAGE = dict(
    read=[
        'Give me index-card notes on it.',
        'What is the backbone of this, in order?',
        'Is this worth keeping for my piece? Say why.',
        'Translate it into everyday speech.',
        'What would a curious reader remember a week later?',
        'harvest the useful facts, skip the colour.',
        'Which example in it travels best to a general audience?',
    ],
    compare=[
        'Lay passage A beside passage B and tell me what each contributes.',
        'Would A and B fit in the same section? Argue it.',
        'Where does B complicate the picture A gives?',
        'Weigh A against B for reliability.',
        'braid A and B into one short account.',
        'Pick the better of A or B for an opening, with a reason.',
        'What thread connects A to B, if any?',
    ],
    doubt=[
        'Play fact-checker. What would you query?',
        'Where is this smoothing over a mess?',
        'Which claim would embarrass me if it turned out wrong?',
        'What is asserted as settled that probably is not?',
        'how do they actually know any of this.',
        'Spot the leap in reasoning.',
    ],
    experiment=[
        'How could a modest study check the central claim?',
        'What observation would change your mind about it?',
        'Imagine a student project on this. What would they do?',
        'Name the measurement that matters and how to take it.',
        'What natural experiment might already exist for it?',
        'design me a fair test, cheap version.',
    ],
    writeup=[
        'Write me the paragraph, warm but exact.',
        'Draft an opening hook from this that is not clickbait.',
        'Turn it into a sidebar of about eighty words.',
        'Now compose the closing lines.',
        'give me prose I could paste straight in.',
        'Write the bridge sentence from my previous section into this one.',
    ],
)

# ---- the thread of a chatter ------------------------------------------------------------------------------------------
PLANS = {
    'clearout': dict(ref="clearing out my grandad's flat",
                     open=["I have got until {month} to clear my grandad's flat in {place}, and only {person} has offered to help."],
                     worry=['There are forty years of paperwork in there.', 'I cry every time I open a drawer.',
                            '{person} wants to bin things far faster than I do.', 'A removal quote came in above {budget} euros.'],
                     change=['The landlord gave us an extra fortnight.', 'My aunt has suddenly claimed the piano.',
                             'We are donating the furniture instead of selling it.', '{person} can only do evenings now.']),
    'stall': dict(ref='my market stall',
                  open=['I booked a stall at the {month} craft market in {place} to sell my candles, with {budget} euros to set up.'],
                  worry=['What if nobody stops at the table?', 'I have no idea what to charge.',
                         'The wax delivery is running late.', '{person} thinks my labels look homemade, and not in a good way.'],
                  change=['I got moved to an indoor pitch.', '{person} will mind the stall with me after all.',
                          'I am adding soap to the range.', 'They now want card payments only.']),
    'repaircafe': dict(ref='the repair cafe',
                       open=['Me and {person} want to start a monthly repair cafe in {place}, first one in {month}.'],
                       worry=['We have one person who can solder and that is it.', 'Insurance is a mystery to me.',
                              'The hall charges more than I expected.', 'People may just dump broken junk on us.'],
                       change=['The library offered a room for free.', 'A retired electrician wants to join.',
                               '{person} has to step back to one afternoon.', 'We are doing clothes mending first.']),
    'nights': dict(ref='switching to night shifts',
                   open=['I start night shifts in {month} at a depot outside {place}, and {person}, who I live with, works days.'],
                   worry=['I cannot sleep when it is light.', 'We will barely see each other.',
                          'I tend to live on crisps when tired.', 'The last bus leaves before my shift ends.'],
                   change=['It is now four nights on and four off.', '{person} moved to an earlier start.',
                           'A colleague offered me lifts for petrol money.', 'My start date slipped by two weeks.']),
    'concert': dict(ref='the fundraising concert',
                    open=['I agreed to run a fundraising concert for the school in {place} this {month}; {budget} euros is the float.'],
                    worry=['The headline act has gone quiet on email.', 'Ticket sales are dreadful so far.',
                           '{person} wants to make a long speech.', 'The hall has one working microphone.'],
                    change=['We are moving it into the sports hall.', 'A local bakery will do refreshments.',
                            'The pupils now want to open the show.', '{person} took over the raffle.']),
    'smoking': dict(ref='quitting smoking',
                    open=['I am giving up cigarettes on the first of {month}, and {person} has promised to nag me.'],
                    worry=['My whole break at work is built around it.', 'I snap at people by midday.',
                           '{person} still smokes on our balcony.', 'I worry about putting on weight.'],
                    change=['I had one at a wedding and feel stupid.', 'I am trying the patches now.',
                            'The date moved up, I threw the packet out today.', '{person} decided to quit too.']),
    'album': dict(ref="the songs I am recording for mum",
                  open=['I want to record five songs for my mum, who lives in {place}, before her birthday in {month}; {person} plays guitar.'],
                  worry=['My voice cracks on the high bits.', 'The neighbours bang on the wall.',
                         'Studio time costs more than {budget} euros.', '{person} keeps cancelling rehearsals.'],
                  change=['We cut it to three songs.', 'A friend lent us a decent microphone.',
                          'Mum is visiting early, so there is less time.', '{person} suggested adding one original.']),
    'interview': dict(ref='that job interview',
                      open=['I have a second interview in {place} in early {month}, and {person} is letting me stay over.'],
                      worry=['I ramble when I am nervous.', 'There is a gap on my CV I cannot dress up.',
                             'The train is often cancelled.', 'They want a presentation and I hate slides.'],
                      change=['It has been moved online.', 'Now there will be three people on the panel.',
                              '{person} did a mock round and was brutal.', 'The role turns out to include travel.']),
}
PLAN_STAGE = dict(
    start=[
        'Help, where is the thread I pull first?', 'What would you nail down this week?', 'Ask me whatever you need, then suggest an order.',
        'Am I underestimating this badly?', 'Sketch the next month in rough blocks.', 'What do sensible people do at this point?',
        'Tell me the two things that cannot slip.',
    ],
    details=[
        'Which job should I hand to someone else?', 'Break the money down for me, roughly.', 'What is worth buying or booking early?',
        'Write the text I send when asking for a favour.', 'What would make it feel less like a chore?', 'Give me a kit list, nothing I will not use.',
        'What is a painless way to keep track of it all?', 'Which corner can I cut without regret?',
    ],
    worry=[
        'Is this a real problem or just nerves?', 'What is the plain fix?', 'How would a calmer person handle it?',
        'Give me words to say to them.', 'Should I have a fallback, and what?', 'Talk me through the worst case and the likely case.',
        'I keep lying awake on this one. Thoughts?', 'What can I do about it in ten minutes tonight?',
    ],
    change=[
        'Redo the order of jobs with that in mind.', 'Good news or bad, do you reckon?', 'What falls off the list now?',
        'Who needs telling first, and how?', 'Does the money still add up?', 'Is it time to scale the whole thing back?',
        'Make me a fresh plan for the next two weeks.', 'What did we assume that no longer holds?',
    ],
    wrap=[
        'What is the last-day checklist?', 'Help me write the thank-you note afterwards.', 'One pep talk for the morning, please.',
        'What would you let go of at this stage?', 'How do I tell afterwards whether it worked?', 'Run the day through hour by hour.',
        'Anything obvious I am about to forget?',
    ],
)
PLAN_BACK = [
    'Update on {ref}.', 'Right, {ref}, round two.', 'Can we pick up {ref}?', 'You know I mentioned {ref}?', 'Still wrestling with {ref}.',
    'Another evening, more {ref}.', 'This is about {ref} again, sorry.', 'Progress report, sort of: {ref}.', 'I never finished telling you about {ref}.',
]

# ---- follow-ups that react to the previous answer: (template, fallback) ------------------------------------------------
REACT = dict(
    code=[
        ('"{quote}" is the bit I do not buy. Why?', 'There is a bit of that I do not buy. Walk me through the reasoning.'),
        ('Turn "{quote}" into an assert.', 'Turn your main worry into an assert.'),
        ('Trace {name} from where it is set to where it is read.', 'Trace the key value from where it is set to where it is read.'),
        ('Does {name} need to exist at all?', 'Is there a variable there that need not exist at all?'),
        ('Given no input at all, what value does {name} end up with?', 'Feed it nothing at all: what comes back?'),
        ('Sketch the patch for "{item}" only.', 'Sketch the patch for your first suggestion only.'),
        ('"{item}" sounds like over-engineering. Change my mind.', 'Some of that sounds like over-engineering. Change my mind.'),
        ('Order the work if I start with "{item}".', 'Order the work for me, one step at a time.'),
        ('About your closing line, "{last_line}" Does it hold under load?', 'Does your conclusion hold under load?'),
        ('Prove "{quote}" with a three line example.', 'Prove your point with a three line example.'),
        ('Print {name} at the top of the loop, what would I see?', 'If I add a print there, what would I see?'),
    ],
    research=[
        ('Where does the text license "{quote}"?', 'Where does the text license that?'),
        ('Soften "{quote}" for print.', 'Soften your boldest sentence for print.'),
        ('Make "{item}" the heading and write what goes under it.', 'Make a heading of your best point and write what goes under it.'),
        ('Is "{item}" cause or just correlation?', 'Is any of that just correlation?'),
        ('I doubt a reader will follow "{item}". Simplify.', 'I doubt a reader will follow all that. Simplify.'),
        ('Your sign-off was "{last_line}" Would an expert sign it too?', 'Would an expert sign off on your conclusion?'),
        ('Give the other side of "{quote}".', 'Give the other side of that.'),
        ('One number to go with "{item}", if the source has one.', 'One number to go with your main point, if the source has one.'),
        ('Turn "{quote}" into a question for an interview.', 'Turn that into a question for an interview.'),
        ('Which part of the passage is behind "{item}"?', 'Which part of the passage is behind your second point?'),
    ],
    chat=[
        ('Ooh, "{item}". How does a person actually do that?', 'Ooh. How does a person actually do that?'),
        ('I would sooner skip "{item}". Allowed?', 'I would sooner skip the dullest step. Allowed?'),
        ('"{quote}", says who?', 'Says who?'),
        ('Break "{item}" into baby steps.', 'Break the first step into baby steps.'),
        ('What could go sideways with "{item}"?', 'What could go sideways with that?'),
        ('You signed off with "{last_line}" Do you mean it?', 'Do you really mean that last bit?'),
        ('Price up "{item}" for me.', 'Price that up for me.'),
        ('Somehow "{quote}" cheered me up. More like that?', 'That cheered me up a bit. More like that?'),
        ('Could someone else take on "{item}" for me?', 'Could someone else take part of that on for me?'),
        ('Give me the exact words for "{item}".', 'Give me the exact words I should use.'),
    ],
    spanish=[
        ('Eso de «{quote}», ¿de dónde sale?', 'Eso último, ¿de dónde sale?'),
        ('Cuéntame cómo se hace lo de «{item}».', 'Cuéntame cómo se hace lo primero.'),
        ('Me salto «{item}», ¿vale?', 'Me salto el paso más pesado, ¿vale?'),
        ('Has acabado con «{last_line}» ¿Lo dices en serio?', '¿Lo último lo dices en serio?'),
        ('«{quote}» me suena raro. Acláramelo.', 'Algo me suena raro. Acláramelo.'),
        ('Ponme un caso práctico de «{item}».', 'Ponme un caso práctico.'),
        ('¿Cuánto rato lleva «{item}»?', '¿Cuánto rato lleva todo eso?'),
        ('Reescribe «{quote}» para un niño.', 'Reescríbelo para un niño.'),
    ],
)

# ---- voices: (name, way, openers, closers) ----------------------------------------------------------------------------
VOICES = [
    ('dockside', 'plain', ['Alright?', 'Here we go then.', 'Got a sec?'], ['Cheers for that.', 'No rush, shift starts later.', 'Nice one.']),
    ('lecturer', 'plain', ['Let me set the scene.', 'A question for you.', 'Consider this, if you would.'],
     ['Justify your answer.', 'I shall be interested in your reasoning.', 'Do be precise.']),
    ('phone_thumbs', 'typos', ['omg ok', 'wait wait', 'on the bus'], ['sry autocorrect', 'gotta run soon', 'ily']),
    ('newcomer', 'nonnative', ['Good evening, I am new user here.', 'My friend told me ask you.', 'I try to write in English.'],
     ['Sorry for my grammar.', 'Please answer slowly and clear.', 'It is for my work, very important.']),
    ('rambler', 'commas', ['oh before i forget', 'funny story but skip that', 'honestly not sure how to put this'],
     ['does that make sense, probably not', 'i will stop typing now', 'you get what i mean']),
    ('nightowl', 'lower', ['cant sleep so.', 'late one again.', 'quiet house, finally.'], ['then bed. promise.', 'no essays pls', 'ok yawning now']),
    ('listmaker', 'numbered', ['Jotting this down in order.', 'Couple of bits.', 'From my notebook:'],
     ['Tick them off one by one.', 'Keep my numbering.', 'Short line per item.']),
    ('wry', 'plain', ['Another day, another puzzle.', 'Brace yourself.', 'You will love this one.'],
     ['Be gentle.', 'Surprise me.', 'I can take the truth.']),
    ('gran', 'plain', ['Hello dear.', 'Now then, I wonder if you can help.', 'I am not very good with these things.'],
     ['Bless you.', 'Take your time.', 'My grandson set this up for me.']),
    ('sporty', 'lower', ['quick one between sets.', 'just back from a run.', 'ok team.'], ['boom, thanks', 'hit me with it', 'keep it punchy']),
]

TOPICS = """narrowboating; letterpress printing; sea shanty singing; allotment keeping; volunteering at a food bank; tandem riding;
dry stone walling; visiting lighthouses; keeping axolotls; hand spinning wool; bell ringing; night photography; restoring old radios;
clog dancing; puzzle lock picking; making marmalade; drinking loose leaf oolong; metal detecting; rockpooling; hedge laying;
barbershop singing; curling; korfball; snorkelling; hillwalking with a compass; canoe camping; slacklining; fencing; roller derby;
ultimate frisbee; the game of go; backgammon; bridge as a card game; jigsaw puzzling; miniature painting; puppet making; shadow theatre;
zine making; linocut carving; natural dyeing; visible mending; shoe repair; knife sharpening; basket weaving; stained glass;
wild swimming etiquette; volunteering on heritage railways; moth trapping; lichen spotting; tide pool sketching; cloud watching;
recording birdsong; keeping a weather log; sundial making; pinhole photography; stop motion animation; writing letters by hand;
memorising poetry; storytelling circles; debating; amateur radio; orchestral percussion; accordion playing; harmonica playing;
steel pan drumming; bhangra; flamenco clapping; swing dancing; tai chi; kettlebell training; pilates; nordic skiing; sledging;
perry tasting; cider pressing; nettle cooking; dumpling folding; flatbread baking; sorbet making; olive curing; mustard making;
tempering spices; growing chillies; saving seeds; wormery keeping; guerrilla gardening; community choirs for non-singers"""

TOPICS_ES = """el ganchillo; la cría de caracoles; el remo en piragua doble; la filatelia; el coro del barrio; la observación de nubes;
la encuadernación; el billar; la petanca; el dominó; la jota aragonesa; el mus; la elaboración de mermelada; el injerto de frutales;
la restauración de muebles viejos; la escritura de cartas; el teatro de sombras; la marcha nórdica; el kayak de mar; la papiroflexia;
la cocina de aprovechamiento; el huerto escolar; la radioafición; la talla de madera"""

PROJECTS = """Tamarind Quartz Pelican Sorrel Bittern Cairn Damson Gannet Hornbeam Jackdaw Kelp Lupin Merlin Nutmeg Obsidian Pumice
Rowan Samphire Teasel Umber Vetch Whimbrel Yarrow Anvil Buttress Corbel Dovetail Eyrie"""
PEOPLE = """Bronagh Tobiah Ximena Kwame Solveig Dmitri Halima Cormac Perpetua Ignatius Zsofia Leopold Maren Oskar Fenwick Nkechi
Rhiannon Stellan Ottoline Jarrah Benedek Siobhan Ansel Morwenna"""
PLACES = """Whitby Hereford Narvik Szeged Ferrara Lugo Kalmar Ypres Bamberg Tartu Matera Kotor Ennis Zwolle Cuenca Hallstatt
Sligo Pecs Vaasa Trier Arbroath Ourense Kaunas Regensburg"""
MONTHS = ['November', 'December', 'January', 'February']
BUDGETS = [250, 375, 550, 700, 1100, 1750]
DAYS = ['by Wednesday week', 'at half term', 'on the second of the month', 'ahead of the spring issue', 'first thing Monday',
        'in about ten days', 'once the holidays end', 'before the printers close']

CODE_AND = [
    'Its sibling function is this:', 'also dragging this one in:', 'Second exhibit:', 'The two are tangled up, so:',
    'This lives nearby and matters:', 'Compare with its neighbour:', 'One more from the same area:', 'and the helper-ish one',
    'I suspect you need to see this as well:', 'Attached underneath, another one:',
]

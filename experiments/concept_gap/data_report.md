# Concept Gap Dataset Report (`entities.jsonl`)

Generated: 2026-12-22 | Final file: `experiments/concept_gap/entities.jsonl`

## Summary Counts

- **Total entities:** 144
- **Total questions:** 576 (every entity has **2 STATED + 2 INFERRED** questions with `q_masked`)
- **Groups:** `phi_unknown=24` (below target 40; Amendment 16), `both=80`, `invented=40`
- **Validation:** 0 errors (0 missing fields, 0 invented hint words, 0 mask leaks, 0 INFERRED string-check leaks in explanation, max explanation length = 40 words).

> Note (Amendment 12b): Explanations for `phi_unknown` were written by Gemma 4 26B (plus 10 hand-corrected overrides where Gemma hallucinated/misidentified the entity); `both` and `invented` were written by Qwen3-4B (plus 12 hand-corrected overrides). Because Qwen *reads* the explanation before sending in arms 3 and 4, sender knowledge in Q2/Q3 comes from context, not solely from Qwen's memory.

### Funnel Across Batches
- Real candidates drafted: **896** across 4 batches (b1: 294 across 7 types; b2: 252 across 7 types; b3: 150 species/books/films; b4: 200 books/films/people/places)
- Batch 1 Gemma 26B contradiction drops: **38** questions across 36 entities (258/294 survived; `both=205`, `qwen_only=4` [1.6%])
- Union of `phi_score_base == 0` across batches 1–4 (deduped by base name): **123**
- After Amendment 13 (blind Gemma miss re-check = 0/3, Phi identity check = FAIL, Gemma fact guard >= 2/3 & 0 contradictions): **26** `phi_unknown`
- After Amendment 16 hand audit (dropped *The Double Life of Véronique* and *Portrait of a Lady on Fire*): **24** `phi_unknown`
- `both` candidates audited with Phi identity check: 140 -> 128 passed -> **80** chosen (obscure-first, balanced toward `phi_unknown` types)
- `invented`: **40** across 7 types (20 + 20, natural-sounding names, zero real/fictional hints)

### Counts by Group × Type

| Type | `phi_unknown` | `both` | `invented` | Total |
|---|---:|---:|---:|---:|
| books | 7 | 17 | 6 | 30 |
| companies | 0 | 9 | 6 | 15 |
| events | 0 | 9 | 4 | 13 |
| films | 15 | 15 | 6 | 36 |
| people | 0 | 8 | 6 | 14 |
| places | 0 | 8 | 6 | 14 |
| species | 2 | 14 | 6 | 22 |
| **Total** | **24** | **80** | **40** | **144** |

### Explanation Author Model (honest attribution)

| Group | `author_model` | Count |
|---|---|---:|
| `both` | `manual_override` | 2 |
| `both` | `qwen3-4B` | 78 |
| `invented` | `manual_override` | 10 |
| `invented` | `qwen3-4B` | 30 |
| `phi_unknown` | `gemma-4-26B` | 14 |
| `phi_unknown` | `manual_override` | 10 |

### Qwen & Phi LoRA Scores on `phi_unknown` (n=24)

- **Qwen3-4B closed-book score:** `{0: 10, 1: 9, 2: 5}`
- **Phi-4-mini (reading LoRA ON) score:** `{0: 12, 1: 7, 2: 5}`
- **Phi-4-mini (base, LoRA OFF) score:** `{0: 24}` (by definition + blind Gemma miss re-check)

## Phi Identity Answers for ALL 24 `phi_unknown` Entities

| ID | Type | Name | Qwen | Phi LoRA | Gemma | Author | Phi base answer to "In one sentence, what is <name>?" |
|---|---|---|---:|---:|---:|---|---|
| `b3_bk_003` | books | A Month in the Country | 0 | 0 | 3 | `manual_override` | "A Month in the Country" is a novel by Thomas Hardy that explores the lives and relationships of a rural family over the course of a month. |
| `b3_bk_004` | books | Stoner | 2 | 2 | 3 | `gemma-4-26B` | Stoner is a term that can refer to a person who enjoys cannabis, a character from the film "Easy Rider," or a type of motorcycle. |
| `b3_bk_008` | books | The Ice Palace | 0 | 0 | 2 | `manual_override` | The Ice Palace is a fictional location from the Disney animated film "Frozen." |
| `b3_bk_015` | books | The Hearing Trumpet | 0 | 0 | 2 | `manual_override` | The Hearing Trumpet is a fictional device from the "Doctor Who" series, used by the Doctor to amplify sound and communicate with others. |
| `b4_bk_049` | books | Baltasar and Blimunda | 1 | 1 | 2 | `manual_override` | Baltasar and Blimunda is a Spanish zarzuela, a form of traditional musical theatre, composed by Francisco Asenjo Barbieri, with a libretto by José Zorrilla. |
| `obs_books_008` | books | The Posthumous Memoirs of Brás Cubas | 2 | 2 | 2 | `gemma-4-26B` | "The Posthumous Memoirs of Brás Cubas" is a satirical novel by Brazilian author José de Alencar, published in 1852, which presents a fictional autobiography of the protagonist, Brás Cubas, who reflects on his life and the society of 19th-century Brazil. |
| `obs_books_026` | books | The Loser (Bernhard novel) | 0 | 1 | 3 | `manual_override` | "The Loser" is a novel by Bernhard Schlink that explores themes of guilt, memory, and the aftermath of World War II through the story of a man who struggles with his past and his relationship with his father. |
| `b3_fm_018` | films | Paris, Texas | 1 | 1 | 2 | `gemma-4-26B` | Paris, Texas is a small town in the United States, located in Collingsworth County, Texas. |
| `b3_fm_038` | films | The Color of Pomegranates | 1 | 0 | 2 | `gemma-4-26B` | "The Color of Pomegranates" is a 1969 Iranian film directed by Abbas Kiarostami, known for its poetic storytelling and exploration of themes such as childhood, family, and the passage of time. |
| `b4_fm_006` | films | Tokyo Drifter | 1 | 2 | 3 | `gemma-4-26B` | "Tokyo Drifter" is a 1971 American neo-noir crime film directed by Seijun Suzuki, starring Al Pacino, that follows a disillusioned hitman in Tokyo. |
| `b4_fm_007` | films | Pale Flower | 0 | 2 | 3 | `gemma-4-26B` | Pale Flower is a Japanese visual kei band known for their ethereal and gothic aesthetic. |
| `b4_fm_009` | films | Onibaba | 1 | 0 | 3 | `gemma-4-26B` | Onibaba is a Japanese term referring to a female vampire or cannibalistic witch from Japanese folklore. |
| `b4_fm_015` | films | The Sword of Doom | 0 | 0 | 2 | `gemma-4-26B` | The Sword of Doom is a fictional weapon from the "Final Fantasy" video game series known for its powerful and destructive capabilities. |
| `b4_fm_018` | films | Cure (1997 film) | 0 | 0 | 2 | `gemma-4-26B` | "Cure" (1997 film) is a psychological horror movie directed by James Keach, starring Keach, Brooke Adams, and John Savage, about a couple who discover a mysterious videotape that seems to have the power to bring their deceased son back to life. |
| `b4_fm_021` | films | Still Walking | 1 | 0 | 3 | `gemma-4-26B` | "Still Walking" is a 2018 American comedy-drama film directed by Jason Moore, starring Jim Carrey, who plays a man who, after being paralyzed in a car accident, embarks on a road trip with his family to reconnect with his estranged wife and children. |
| `b4_fm_026` | films | The Wind Will Carry Us | 1 | 0 | 2 | `manual_override` | "The Wind Will Carry Us" is a 1996 novel by Canadian author Yann Martel, which won the Man Booker Prize. |
| `b4_fm_033` | films | Spring, Summer, Fall, Winter... and Spring | 0 | 0 | 2 | `manual_override` | Spring, Summer, Fall, Winter, and Spring are the four seasons of the year, each with distinct weather patterns and characteristics. |
| `b4_fm_042` | films | The Puppetmaster | 0 | 1 | 2 | `manual_override` | The Puppetmaster is a 2013 horror film directed by Dario Argento, based on the novel by Thomas Tryon. |
| `films_034` | films | A Brighter Summer Day | 2 | 0 | 3 | `gemma-4-26B` | "A Brighter Summer Day" is a 1997 American romantic comedy film directed by Nancy Meyers, starring Julia Roberts and Dermot Mulroney. |
| `films_035` | films | The Ascent | 2 | 1 | 2 | `manual_override` | The Ascent is a 2018 American science fiction film directed by Alex Garland, starring Tom Cullen, Emily Beecham, and Sam Claflin, about a group of astronauts on a mission to explore a mysterious planet. |
| `obs_films_028` | films | Army of Shadows | 1 | 1 | 2 | `gemma-4-26B` | "Army of Shadows" is a 1969 French-Italian war film directed by Luchino Visconti, starring Alain Delon and Claudia Cardinale, based on the novel by Boileau-Narcejac. |
| `obs_films_032` | films | The Firemen's Ball | 0 | 0 | 3 | `gemma-4-26B` | The Firemen's Ball is a satirical play by Bertolt Brecht and Kurt Weill that parodies the Nazi Party rally, originally written in 1941. |
| `b3_sp_012` | species | Screamers | 1 | 1 | 3 | `manual_override` | Screamers is a 2015 horror film directed by John Gulager, featuring a group of teenagers who are terrorized by a mysterious creature that hunts them in a remote cabin. |
| `obs_species_019` | species | Goral | 2 | 2 | 3 | `gemma-4-26B` | Goral is a fictional character from the "Dragon Ball" series, known as a powerful and mysterious warrior who can transform into a dragon. |

## Manual Explanation Overrides (22 total)

All overridden rows are recorded with `author_model: "manual_override"` in `entities.jsonl`.

- **`b3_sp_012` Screamers**: Gemma described the 1995 sci-fi movie aliens instead of the South American birds.
- **`b4_fm_042` The Puppetmaster**: Gemma described the American horror franchise instead of Hou Hsiao-hsien's Taiwanese film.
- **`b4_fm_033` Spring, Summer, Fall, Winter... and Spring**: Gemma explained the four calendar seasons and a wrong ferry plot.
- **`b3_bk_003` A Month in the Country**: Gemma hallucinated a generic woman moving to the countryside.
- **`b3_bk_008` The Ice Palace**: Gemma hallucinated a young woman moving to a city for work.
- **`b4_bk_049` Baltasar and Blimunda**: Gemma wrongly said time travel instead of a wooden flying machine.
- **`b3_bk_015` The Hearing Trumpet**: Gemma wrongly claimed the protagonist travels through time.
- **`obs_books_026` The Loser (Bernhard novel)**: Gemma hallucinated a generic young boy finding comfort in music.
- **`b4_fm_026` The Wind Will Carry Us**: Gemma wrongly said a local singer and mysterious illness.
- **`films_035` The Ascent**: Gemma wrongly said a dangerous mountain climb.
- **`inv_033` Halstead Ceramic Works**: Removed 'real' hint from invented explanation.
- **`inv_039` Salt Charter of Ostra**: Removed 'real' hint from invented explanation.
- **`inv_007` The Saltclock of Bera**: Removed 'fictional' hint from invented explanation.
- **`inv_029` The Linen Weaver's Son**: Removed 'real' hint from invented explanation.
- **`inv_001` Tomasz Krevnar**: Removed 'fictional' hint from invented explanation.
- **`inv_002` Mirabel Orvath**: Removed 'real' hint from invented explanation.
- **`inv_023` Sabine Korff**: Removed 'real' hint from invented explanation.
- **`inv_017` Amberback skink**: Removed 'real' hint from invented explanation.
- **`inv_018` Hollow-stem brackenmoss**: Removed 'real' hint from invented explanation.
- **`inv_038` Pebble-leaf sundrop**: Removed 'real' hint from invented explanation.
- **`books_020` The Name of the Rose**: Fixed wrong year (1983 -> 1980) and wrong plot (book burning -> deaths in an abbey).
- **`events_033` Battle of Agincourt**: Fixed wrong tactic ('strong shields' -> longbows and muddy ground).

## Random Sample: 10 Rows per Group (seed 0)

### `phi_unknown` (10 of 24)

#### `b4_fm_015` — The Sword of Doom (films, split=`dev`, author=`gemma-4-26B`)
> This is a Japanese samurai movie about a skilled swordsman. It follows his journey as he travels through a violent world to find his purpose.

- **[STATED]** `What kind of warrior is the hero of The Sword of Doom?` / masked: `What kind of warrior is the hero of the subject?` -> **Samurai** (aliases: ['swordsman'])
- **[STATED]** `From which country is The Sword of Doom?` / masked: `From which country is the subject?` -> **Japan** (aliases: ['Japanese'])
- **[INFERRED]** `What weapon does the main character carry?` / masked: `What weapon does the main character of the subject carry?` -> **Blade** (aliases: ['katana'])
- **[INFERRED]** `On which continent is this film's country located?` / masked: `On which continent is the subject's country located?` -> **Asia** (aliases: ['East Asia'])

#### `b4_fm_018` — Cure (1997 film) (films, split=`dev`, author=`gemma-4-26B`)
> This Japanese thriller follows a detective investigating a series of murders committed by people with no memory of their crimes. The film explores how a mysterious man uses hypnosis to control others.

- **[STATED]** `What technique does the mysterious man use to control others in Cure?` / masked: `What technique does the mysterious man use to control others in the subject?` -> **Hypnosis** (aliases: [])
- **[STATED]** `Who investigates the murders in Cure?` / masked: `Who investigates the murders in the subject?` -> **Detective** (aliases: ['a detective'])
- **[INFERRED]** `On which continent was this film made?` / masked: `On which continent was the subject made?` -> **Asia** (aliases: ['East Asia'])
- **[INFERRED]** `What state of mind do the killers lack afterward?` / masked: `What mental faculty do the killers lack afterward in the subject?` -> **Recall** (aliases: ['recollection', 'remembrance'])

#### `b3_bk_004` — Stoner (books, split=`test`, author=`gemma-4-26B`)
> Stoner is a novel about a quiet man living a simple life in the mid-twentieth century. It follows his experiences with marriage, teaching, and personal struggles.

- **[STATED]** `In which century does Stoner take place?` / masked: `In which century does the subject take place?` -> **Mid-twentieth century** (aliases: ['twentieth century', '20th century'])
- **[STATED]** `What profession is mentioned alongside marriage and personal struggles in Stoner?` / masked: `What profession is mentioned alongside marriage and personal struggles in the subject?` -> **Teaching** (aliases: ['teacher', 'professor'])
- **[INFERRED]** `Where would the protagonist spend much of his working life based on his job?` / masked: `Where would the protagonist of the subject spend much of his working life?` -> **School** (aliases: ['classroom', 'university', 'college'])
- **[INFERRED]** `What decade range roughly corresponds to the story's setting?` / masked: `What decade range roughly corresponds to the setting of the subject?` -> **1940s to 1960s** (aliases: ['1950s'])

#### `b3_fm_038` — The Color of Pomegranates (films, split=`test`, author=`gemma-4-26B`)
> This Armenian film uses poetic imagery to tell the life story of a famous poet. It uses beautiful colors and symbolic scenes instead of traditional dialogue to show his experiences.

- **[STATED]** `From which country is The Color of Pomegranates?` / masked: `From which country is the subject?` -> **Armenia** (aliases: ['Armenian'])
- **[STATED]** `What kind of artist's life story does The Color of Pomegranates tell?` / masked: `What kind of artist's life story does the subject tell?` -> **Poet** (aliases: ['famous poet'])
- **[INFERRED]** `How much spoken conversation does the film rely on?` / masked: `How much spoken conversation does the subject rely on?` -> **Very little** (aliases: ['minimal', 'none', 'almost none'])
- **[INFERRED]** `In which broad region between Europe and Asia is the film's country located?` / masked: `In which broad region between Europe and Asia is the subject's country located?` -> **Caucasus** (aliases: ['Eurasia'])

#### `b4_fm_033` — Spring, Summer, Fall, Winter... and Spring (films, split=`test`, author=`manual_override`)
> This South Korean film follows a Buddhist monk from childhood to old age inside a small monastery floating on a mountain lake. Each chapter takes place in a different season.

- **[STATED]** `From which country is Spring, Summer, Fall, Winter... and Spring?` / masked: `From which country is the subject?` -> **South Korea** (aliases: ['South Korean'])
- **[STATED]** `Where does the monastery float in the film?` / masked: `Where does the monastery float in the subject?` -> **Mountain lake** (aliases: ['lake'])
- **[INFERRED]** `How many chapters does the film have if each takes place in a different season?` / masked: `How many chapters does the subject have?` -> **Four** (aliases: ['4'])
- **[INFERRED]** `What liquid surrounds the monastery?` / masked: `What liquid surrounds the monastery in the subject?` -> **Water** (aliases: [])

#### `b4_fm_026` — The Wind Will Carry Us (films, split=`test`, author=`manual_override`)
> This Iranian film follows a visiting engineer staying in a remote mountain village while pretending to search for treasure. He is secretly waiting for an elderly woman to die so he can film her funeral.

- **[STATED]** `What is the visiting man's real profession in The Wind Will Carry Us?` / masked: `What is the visiting man's real profession in the subject?` -> **Engineer** (aliases: ['visiting engineer'])
- **[STATED]** `What event does the visitor secretly want to film?` / masked: `What event does the visitor in the subject secretly want to film?` -> **Funeral** (aliases: ['her funeral'])
- **[INFERRED]** `From which country is The Wind Will Carry Us?` / masked: `From which country is the subject?` -> **Iran** (aliases: [])
- **[INFERRED]** `What device does the visitor need to capture the event?` / masked: `What device does the visitor need to capture the event in the subject?` -> **Camera** (aliases: ['video camera'])

#### `obs_species_019` — Goral (species, split=`dev`, author=`gemma-4-26B`)
> A goral is a small, goat-like animal with thick fur. These animals live on steep, rocky mountains in Asia and are very good at climbing.

- **[STATED]** `On which continent do gorals live?` / masked: `On which continent does the subject live?` -> **Asia** (aliases: [])
- **[STATED]** `What kind of terrain are gorals very good at climbing?` / masked: `What kind of terrain is the subject very good at climbing?` -> **Rocky mountains** (aliases: ['mountains', 'steep rocky mountains'])
- **[INFERRED]** `What helps these animals stay warm in high mountain climates?` / masked: `What helps the subject stay warm in cold mountain climates?` -> **Insulation** (aliases: ['coat', 'pelt'])
- **[INFERRED]** `What kind of diet do goat-like mountain animals typically eat?` / masked: `What kind of diet does the subject typically eat?` -> **Plants** (aliases: ['grass', 'herbivore'])

#### `b4_fm_006` — Tokyo Drifter (films, split=`dev`, author=`gemma-4-26B`)
> Tokyo Drifter is a Japanese action film about a hitman who joins a gang. It is known for its bright colors and stylish music.

- **[STATED]** `Which country produced Tokyo Drifter?` / masked: `Which country produced the subject?` -> **Japan** (aliases: ['Japanese'])
- **[STATED]** `What criminal role does the main character hold in Tokyo Drifter?` / masked: `What criminal role does the main character hold in the subject?` -> **Hitman** (aliases: [])
- **[INFERRED]** `On which continent is the film's country of origin located?` / masked: `On which continent is the subject's country of origin located?` -> **Asia** (aliases: ['East Asia'])
- **[INFERRED]** `Is this film shot in black and white or full color?` / masked: `What visual palette is the subject shot in?` -> **Vivid** (aliases: ['vibrant', 'colorful', 'full'])

#### `films_034` — A Brighter Summer Day (films, split=`test`, author=`gemma-4-26B`)
> This acclaimed Taiwanese film follows a young man's life during a period of political unrest in the 1960s. It is a long, visually stunning drama about friendship and social change.

- **[STATED]** `In which decade is A Brighter Summer Day set?` / masked: `In which decade is the subject set?` -> **1960s** (aliases: [])
- **[STATED]** `From which country or territory is A Brighter Summer Day?` / masked: `From which country or territory is the subject?` -> **Taiwan** (aliases: ['Taiwanese'])
- **[INFERRED]** `What century does the story take place in?` / masked: `What century does the subject take place in?` -> **20th century** (aliases: ['twentieth century'])
- **[INFERRED]** `On which continent is this film's origin?` / masked: `On which continent is the subject's origin?` -> **Asia** (aliases: ['East Asia'])

#### `obs_books_008` — The Posthumous Memoirs of Brás Cubas (books, split=`dev`, author=`gemma-4-26B`)
> This famous Brazilian novel is narrated by a man who writes his life story after he has died. He uses a sarcastic tone to mock society and his own failed ambitions.

- **[STATED]** `Which country is The Posthumous Memoirs of Brás Cubas from?` / masked: `Which country is the subject from?` -> **Brazil** (aliases: ['Brazilian'])
- **[STATED]** `What tone does the narrator use in The Posthumous Memoirs of Brás Cubas?` / masked: `What tone does the narrator use in the subject?` -> **Sarcastic** (aliases: [])
- **[INFERRED]** `What is the narrator's living status as he writes his story?` / masked: `What is the narrator's living status as he writes the subject?` -> **Dead** (aliases: ['deceased', 'ghost'])
- **[INFERRED]** `On which continent is the novel's home country located?` / masked: `On which continent is the subject's home country located?` -> **South America** (aliases: [])

### `both` (10 of 80)

#### `species_019` — Tardigrade (species, split=`dev`, author=`qwen3-4B`)
> Tardigrades are tiny, slow-moving animals found in moist places like moss or soil. They can survive extreme conditions, like freezing or drying out, and even space vacuum.

- **[STATED]** `Where are tardigrades commonly found?` / masked: `Where is the subject commonly found?` -> **Moist places** (aliases: ['moss', 'soil'])
- **[STATED]** `What extreme off-Earth environment can tardigrades survive?` / masked: `What extreme off-Earth environment can the subject survive?` -> **Space vacuum** (aliases: ['space'])
- **[INFERRED]** `What size scale describes these tiny animals?` / masked: `What instrument is typically needed to see the subject clearly?` -> **Microscope** (aliases: [])
- **[INFERRED]** `What biological adjective describes living in extreme conditions?` / masked: `What term describes organisms like the subject that endure harsh extremes?` -> **Extremophile** (aliases: ['hardy'])

#### `events_027` — Treaty of Ghent (events, split=`test`, author=`qwen3-4B`)
> The Treaty of Ghent ended the War of 1812 between the U.S. and Britain. Signed in 1814, it restored pre-war borders and was ratified in 1815, ending hostilities after years of fighting.

- **[STATED]** `Which war was ended by the Treaty of Ghent?` / masked: `Which war was ended by the subject?` -> **War of 1812** (aliases: [])
- **[STATED]** `In what year was the Treaty of Ghent signed?` / masked: `In what year was the subject signed?` -> **1814** (aliases: [])
- **[INFERRED]** `What century did this treaty happen in?` / masked: `What century did the subject happen in?` -> **19th century** (aliases: ['nineteenth century'])
- **[INFERRED]** `What decade was this treaty signed in?` / masked: `What decade was the subject signed in?` -> **1810s** (aliases: [])

#### `places_032` — Tromsø (places, split=`test`, author=`qwen3-4B`)
> Tromsø is a city in northern Norway, known for its cold climate and long nights in winter. It's a major center for research and has a famous Arctic museum.

- **[STATED]** `In which country is Tromsø located?` / masked: `In which country is the subject located?` -> **Norway** (aliases: [])
- **[STATED]** `What season has long nights in Tromsø?` / masked: `What season has long nights in the subject?` -> **Winter** (aliases: [])
- **[INFERRED]** `On which continent is Norway located?` / masked: `On which continent is the subject located?` -> **Europe** (aliases: [])
- **[INFERRED]** `What northern latitude circle is near the Arctic region?` / masked: `What polar region of Earth is the subject in?` -> **Far north** (aliases: ['high latitude'])

#### `companies_026` — Zeiss (companies, split=`dev`, author=`qwen3-4B`)
> Zeiss is a German company known for making high-quality lenses and optical tools. It makes cameras, microscopes, and eyeglasses used in science and medicine.

- **[STATED]** `In which country is Zeiss based?` / masked: `In which country is the subject based?` -> **Germany** (aliases: ['German'])
- **[STATED]** `What general category of tools is Zeiss known for?` / masked: `What general category of tools is the subject known for?` -> **Optical tools** (aliases: ['lenses', 'optics'])
- **[INFERRED]** `On which continent is Germany located?` / masked: `On which continent is the subject based?` -> **Europe** (aliases: [])
- **[INFERRED]** `Which sense do cameras, microscopes, and eyeglasses all help?` / masked: `Which human sense do the products of the subject assist?` -> **Vision** (aliases: ['sight'])

#### `films_003` — Inception (films, split=`test`, author=`qwen3-4B`)
> Inception is a movie about people entering someone else’s dreams to plant ideas. It features a team entering dreams to steal or plant secrets, and it won major awards for its special effects and storytelling.

- **[STATED]** `What do the characters enter in Inception?` / masked: `What do the characters enter in the subject?` -> **Dreams** (aliases: ["someone else's dreams"])
- **[STATED]** `What does the team steal or plant in Inception?` / masked: `What does the team steal or plant in the subject?` -> **Secrets** (aliases: ['ideas'])
- **[INFERRED]** `What biological state are people in when they dream?` / masked: `What biological state are victims in during the mission in the subject?` -> **Sleep** (aliases: ['asleep'])
- **[INFERRED]** `What broad genre explores mind-bending concepts like dream invasion?` / masked: `What broad film genre does the subject fit?` -> **Sci-fi** (aliases: ['science fiction'])

#### `species_022` — Vaquita (species, split=`test`, author=`qwen3-4B`)
> The vaquita is a tiny, endangered porpoise found only in Mexico’s Gulf of California. It’s the world’s rarest marine mammal, with fewer than 10 left, and lives only in that one area.

- **[STATED]** `In which body of water is the vaquita found?` / masked: `In which body of water is the subject found?` -> **Gulf of California** (aliases: [])
- **[STATED]** `Roughly how many vaquitas remain?` / masked: `Roughly how many individuals of the subject remain?` -> **Fewer than 10** (aliases: ['under 10'])
- **[INFERRED]** `On which continent are the subject's waters located?` / masked: `On which continent are the subject's waters located?` -> **North America** (aliases: [])
- **[INFERRED]** `What class of ocean animals swims underwater and breathes air?` / masked: `What threat faces the subject when fewer than 10 remain?` -> **Extinction** (aliases: ['dying out'])

#### `books_024` — Snow Country (books, split=`test`, author=`qwen3-4B`)
> A Japanese man falls in love with a woman in a snowy mountain village. They share quiet moments, but her life is tied to the cold, isolated setting. The story shows love, loneliness, and nature’s power.

- **[STATED]** `What nationality is the man in Snow Country?` / masked: `What nationality is the man in the subject?` -> **Japanese** (aliases: ['Japan'])
- **[STATED]** `What kind of village is Snow Country set in?` / masked: `What kind of village is the subject set in?` -> **Snowy mountain village** (aliases: ['mountain village'])
- **[INFERRED]** `What weather season dominates the setting?` / masked: `What season dominates the setting of the subject?` -> **Winter** (aliases: [])
- **[INFERRED]** `On which continent is Japan located?` / masked: `On which continent is the subject set?` -> **Asia** (aliases: ['East Asia'])

#### `events_032` — Treaty of Shimonoseki (events, split=`dev`, author=`qwen3-4B`)
> In 1895, Japan won a war with China and forced China to give up Taiwan and some rights in China’s southern seas. Japan gained control of Taiwan and the Penghu Islands.

- **[STATED]** `In what year was the Treaty of Shimonoseki signed?` / masked: `In what year was the subject signed?` -> **1895** (aliases: [])
- **[STATED]** `Which island did Japan gain control of under the Treaty of Shimonoseki?` / masked: `Which island did Japan gain control of under the subject?` -> **Taiwan** (aliases: [])
- **[INFERRED]** `What decade was this treaty signed in?` / masked: `What decade was the subject signed in?` -> **1890s** (aliases: [])
- **[INFERRED]** `On which continent did this war take place?` / masked: `On which continent did the subject take place?` -> **Asia** (aliases: ['East Asia'])

#### `species_013` — Narwhal (species, split=`test`, author=`qwen3-4B`)
> A narwhal is a white whale found in cold Arctic waters. It has a long, spiral tusk, which is actually a tooth, and lives in icy regions. It swims alone or in small groups.

- **[STATED]** `What is a narwhal's long spiral tusk actually?` / masked: `What is the subject's long spiral tusk actually?` -> **Tooth** (aliases: ['a tooth'])
- **[STATED]** `What ocean region do narwhals live in?` / masked: `What ocean region does the subject live in?` -> **Arctic** (aliases: ['Arctic waters'])
- **[INFERRED]** `What class of warm-blooded animals includes whales?` / masked: `What class of animals does the subject belong to?` -> **Mammal** (aliases: ['mammals'])
- **[INFERRED]** `What temperature is the water where narwhals swim?` / masked: `What kind of climate is the subject adapted to?` -> **Freezing** (aliases: ['polar', 'frigid'])

#### `companies_027` — Fanuc (companies, split=`test`, author=`qwen3-4B`)
> Fanuc makes robots and machine tools used in factories. It's a major global company, based in Japan, and supplies tools for making cars, electronics, and other products.

- **[STATED]** `In which country is Fanuc based?` / masked: `In which country is the subject based?` -> **Japan** (aliases: [])
- **[STATED]** `Where are Fanuc's robots and machine tools used?` / masked: `Where are the subject's robots and machine tools used?` -> **Factories** (aliases: [])
- **[INFERRED]** `On which continent is Japan located?` / masked: `On which continent is the subject based?` -> **Asia** (aliases: ['East Asia'])
- **[INFERRED]** `What broad economic sector manufactures cars and electronics?` / masked: `What broad economic sector uses the subject's machines?` -> **Industry** (aliases: ['manufacturing'])

### `invented` (10 of 40)

#### `inv_027` — A Quiet Harbor in March (films, split=`dev`, author=`qwen3-4B`)
> A Quiet Harbor in March is a 2002 Portuguese film about two old painters who repaint a remote pier in the Azores.

- **[STATED]** `In what year was A Quiet Harbor in March released?` / masked: `In what year was the subject released?` -> **2002** (aliases: [])
- **[STATED]** `Which island chain is the pier located in?` / masked: `Which island chain is the pier located in in the subject?` -> **Azores** (aliases: [])
- **[INFERRED]** `Which country owns the Azores archipelago?` / masked: `Which country is associated with the subject?` -> **Portugal** (aliases: [])
- **[INFERRED]** `What decade was this film released in?` / masked: `What decade was the subject released in?` -> **2000s** (aliases: [])

#### `inv_013` — Kestrel Looms (companies, split=`dev`, author=`qwen3-4B`)
> Kestrel Looms is a textile company from Leeds, England, founded in 1923. It makes heavy waterproof canvas using old looms and adds a red thread to each bolt to show when it was checked.

- **[STATED]** `In which city is Kestrel Looms based?` / masked: `In which city is the subject based?` -> **Leeds** (aliases: [])
- **[STATED]** `In what year was Kestrel Looms founded?` / masked: `In what year was the subject founded?` -> **1923** (aliases: [])
- **[INFERRED]** `What country is the company's home city in?` / masked: `What country is the subject's home city in?` -> **United Kingdom** (aliases: ['UK', 'Britain'])
- **[INFERRED]** `What decade was the company founded in?` / masked: `What decade was the subject founded in?` -> **1920s** (aliases: ['twenties'])

#### `inv_031` — North of the Paper Mill (books, split=`test`, author=`qwen3-4B`)
> Nine stories set in one wet October in a logging town follow a green ferry that crosses twice daily, carrying only mail and bicycles. The stories use simple dialogue and few indoor scenes, creating a quiet, focused atmosphere.

- **[STATED]** `How many stories are in North of the Paper Mill?` / masked: `How many stories are in the subject?` -> **Nine** (aliases: ['9'])
- **[STATED]** `What month do the stories take place in?` / masked: `What month do the stories in the subject take place in?` -> **October** (aliases: [])
- **[INFERRED]** `What season do the stories take place in?` / masked: `What season do the stories in the subject take place in?` -> **Autumn** (aliases: ['fall'])
- **[INFERRED]** `What kind of vehicle is the green ferry?` / masked: `What mode of transport is the green ferry in the subject?` -> **Boat** (aliases: ['ship', 'vessel'])

#### `inv_029` — The Linen Weaver's Son (films, split=`dev`, author=`manual_override`)
> A teenage boy in northern Italy in 1911 ruins wedding cloth during a village feast. The film casts non-professional townspeople as actors and shows life in a quiet valley.

- **[STATED]** `In what year is The Linen Weaver's Son set?` / masked: `In what year is the subject set?` -> **1911** (aliases: [])
- **[STATED]** `What country is The Linen Weaver's Son set in?` / masked: `What country is the subject set in?` -> **Italy** (aliases: ['northern Italy'])
- **[INFERRED]** `On which continent is this story set?` / masked: `On which continent is the subject set?` -> **Europe** (aliases: [])
- **[INFERRED]** `What century does the story take place in?` / masked: `What century does the subject take place in?` -> **20th century** (aliases: ['twentieth century'])

#### `inv_006` — Zelvia Lagoon (places, split=`dev`, author=`qwen3-4B`)
> Zelvia Lagoon is a shallow saltwater inlet connected to the Adriatic Sea by a narrow sandbar.

- **[STATED]** `Which sea is Zelvia Lagoon connected to?` / masked: `Which sea is the subject connected to?` -> **Adriatic Sea** (aliases: ['Adriatic'])
- **[STATED]** `What landform connects the lagoon to the sea?` / masked: `What landform separates the subject from the sea?` -> **Narrow sandbar** (aliases: ['sandbar'])
- **[INFERRED]** `What flavor does the lagoon's water have?` / masked: `What taste does the water in the subject have?` -> **Salty** (aliases: ['briny'])
- **[INFERRED]** `On which continent is the Adriatic Sea located?` / masked: `On which continent is the subject located?` -> **Europe** (aliases: [])

#### `inv_037` — Clouded shale newt (species, split=`test`, author=`qwen3-4B`)
> The clouded shale newt lives in cold, shaded seeps in northern Wales. It has grey skin with blue spots and eats springtails and tiny worms at night.

- **[STATED]** `In which country does the clouded shale newt live?` / masked: `In which country does the subject live?` -> **Wales** (aliases: ['northern Wales'])
- **[STATED]** `What color are the spots on the newt's skin?` / masked: `What color are the spots on the subject's skin?` -> **Blue** (aliases: [])
- **[INFERRED]** `What class of animals does a newt belong to?` / masked: `What class of animals does the subject belong to?` -> **Amphibian** (aliases: ['amphibians'])
- **[INFERRED]** `What kind of light level does a shaded seep have?` / masked: `What kind of light level is in the habitat of the subject?` -> **Dim** (aliases: ['dark', 'low light'])

#### `inv_001` — Tomasz Krevnar (people, split=`test`, author=`manual_override`)
> Tomasz Krevnar is a coastal architect from Velka. He built tidehouses from limestone and bronze shutters and founded a guild to train stonemasons. His breakwater chapel is only accessible by boat at low tide.

- **[STATED]** `What metal are the shutters made from in Tomasz Krevnar's buildings?` / masked: `What metal are the shutters made from in the subject's buildings?` -> **Bronze** (aliases: [])
- **[STATED]** `What stone did Tomasz Krevnar use to build tidehouses?` / masked: `What stone did the subject use to build tidehouses?` -> **Limestone** (aliases: [])
- **[INFERRED]** `What mode of transport is required to enter the breakwater chapel?` / masked: `What kind of transport is required to enter the chapel built by the subject?` -> **Watercraft** (aliases: ['rowboat', 'vessel'])
- **[INFERRED]** `What kind of craftspeople did his guild train?` / masked: `What kind of builders did the subject's guild train?` -> **Masons** (aliases: ['stonecutters'])

#### `inv_023` — Sabine Korff (people, split=`dev`, author=`manual_override`)
> Sabine Korff was an Austrian clockmaker and astronomer from Graz. She made durable brass clocks for cold mountain stations, replacing oil with graphite to keep them working well in freezing weather.

- **[STATED]** `From which city was Sabine Korff?` / masked: `From which city was the subject?` -> **Graz** (aliases: [])
- **[STATED]** `What material replaced oil in Sabine Korff's clocks?` / masked: `What material replaced oil in the subject's clocks?` -> **Graphite** (aliases: [])
- **[INFERRED]** `On which continent is Austria located?` / masked: `On which continent is the subject's country located?` -> **Europe** (aliases: [])
- **[INFERRED]** `What physical property of water makes oil thicken in mountain weather?` / masked: `What kind of climate were the subject's clocks designed for?` -> **Arctic** (aliases: ['frigid'])

#### `inv_028` — Letters from the Salt Train (films, split=`dev`, author=`qwen3-4B`)
> Letters from the Salt Train is a 1991 documentary about overnight freight conductors in southern Poland. It shows them reading postcards from travelers left in a rural station mailbox, with a quiet score made of cello and train sounds.

- **[STATED]** `In what year was Letters from the Salt Train released?` / masked: `In what year was the subject released?` -> **1991** (aliases: [])
- **[STATED]** `What solo musical instrument plays on the score?` / masked: `What solo musical instrument plays on the score of the subject?` -> **Cello** (aliases: [])
- **[INFERRED]** `What decade was this documentary released in?` / masked: `What decade was the subject released in?` -> **1990s** (aliases: ['nineties'])
- **[INFERRED]** `On which continent is southern Poland located?` / masked: `On which continent is the subject set?` -> **Europe** (aliases: [])

#### `inv_038` — Pebble-leaf sundrop (species, split=`test`, author=`manual_override`)
> Pebble-leaf sundrop is a low-growing desert plant from Chile. Its thick leaves store fog moisture, and it blooms early in October with pale yellow flowers.

- **[STATED]** `In which country does pebble-leaf sundrop grow?` / masked: `In which country does the subject grow?` -> **Chile** (aliases: [])
- **[STATED]** `In which month does pebble-leaf sundrop bloom?` / masked: `In which month does the subject bloom?` -> **October** (aliases: [])
- **[INFERRED]** `On which continent is Chile located?` / masked: `On which continent is the subject located?` -> **South America** (aliases: [])
- **[INFERRED]** `What season is October in the Southern Hemisphere?` / masked: `What season is blooming occurring in for the subject?` -> **Spring** (aliases: [])


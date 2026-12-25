"""CPU only. Builds data.jsonl + splits.json: parallel EN/ES 4-event stories, no names, no numbers, non-cognate answers.
Templates and answer words are disjoint across train/val/test. Deterministic. No model is used."""
import collections, hashlib, json, random, re, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 5150

# english | spanish with article (indefinite, or definite for places) | extra accepted English golds
LEX = {
"object": """key|una llave;hammer|un martillo;candle|una vela;mirror|un espejo;spoon|una cuchara;knife|un cuchillo;umbrella|un paraguas;blanket|una manta;pillow|una almohada;basket|una cesta;rope|una cuerda|cord;broom|una escoba;bucket|un cubo|pail;ring|un anillo;comb|un peine;needle|una aguja;shovel|una pala|spade;ladder|una escalera;toy|un juguete;letter|una carta;box|una caja;clock|un reloj|watch;kettle|una tetera|teapot;pencil|un lápiz;axe|un hacha|ax;whistle|un silbato;coin|una moneda;book|un libro;doll|una muñeca;feather|una pluma|pen;bell|una campana;wheel|una rueda""",
"food": """apple|una manzana;egg|un huevo;strawberry|una fresa;onion|una cebolla;carrot|una zanahoria;grape|una uva;peach|un melocotón;mushroom|una seta;cake|un pastel|pie;cookie|una galleta|biscuit,cracker;chicken|un pollo;watermelon|una sandía;pumpkin|una calabaza|squash;pineapple|una piña;plum|una ciruela;walnut|una nuez|nut;cheese|un queso;eggplant|una berenjena|aubergine;cucumber|un pepino;chickpea|un garbanzo;sandwich|un bocadillo;almond|una almendra""",
"animal": """dog|un perro;horse|un caballo;bird|un pájaro;butterfly|una mariposa;rabbit|un conejo;cow|una vaca;sheep|una oveja;duck|un pato;frog|una rana;fox|un zorro;wolf|un lobo;bear|un oso;owl|un búho;spider|una araña;bee|una abeja;donkey|un burro;goat|una cabra;pig|un cerdo;squirrel|una ardilla;goose|un ganso;deer|un ciervo;ant|una hormiga;worm|un gusano;whale|una ballena;swan|un cisne;turtle|una tortuga|tortoise""",
"clothing": """hat|un sombrero;shirt|una camisa;dress|un vestido;skirt|una falda;scarf|una bufanda;glove|un guante;coat|un abrigo;belt|un cinturón;shoe|un zapato;sock|un calcetín;sweater|un jersey|jersey,jumper;tie|una corbata;apron|un delantal;jacket|una chaqueta;cloak|una capa|cape;slipper|una zapatilla|sneaker;veil|un velo;necklace|un collar;earring|un pendiente|pendant;wig|una peluca""",
"place": """kitchen|la cocina;cellar|el sótano|basement;roof|el tejado|rooftop;well|el pozo;barn|el granero|granary;bridge|el puente;church|la iglesia;beach|la playa;forest|el bosque|woods;attic|el desván|loft;bedroom|el dormitorio;drawer|el cajón;wardrobe|el armario|closet,cupboard,cabinet;hill|la colina;street|la calle;school|la escuela;tower|la torre;square|la plaza|plaza;market|el mercado;lighthouse|el faro;cave|la cueva;fireplace|la chimenea|chimney;oven|el horno;hallway|el pasillo|corridor,hall""",
}
# category -> list of (english fact, spanish fact, english question)
TPL = {
"object": [
("The {R} found a {X} under the bed.", "{R} encontró {X} debajo de la cama.", "What did the {R} find under the bed?"),
("The {R} bought a {X} from a stranger.", "{R} compró {X} a un desconocido.", "What did the {R} buy from a stranger?"),
("The {R} lost a {X} on the way home.", "{R} perdió {X} de camino a casa.", "What did the {R} lose on the way home?"),
("The {R} received a {X} as a gift.", "{R} recibió {X} como regalo.", "What did the {R} receive as a gift?"),
("The {R} wrapped a {X} in old paper.", "{R} envolvió {X} en papel viejo.", "What did the {R} wrap in old paper?"),
("The {R} threw a {X} out of the window.", "{R} tiró {X} por la ventana.", "What did the {R} throw out of the window?")],
"food": [
("The {R} ate a {X} for breakfast.", "{R} comió {X} en el desayuno.", "What did the {R} eat for breakfast?"),
("The {R} dropped a {X} on the floor.", "{R} dejó caer {X} al suelo.", "What did the {R} drop on the floor?"),
("The {R} asked for a {X} at the counter.", "{R} pidió {X} en el mostrador.", "What did the {R} ask for at the counter?"),
("The {R} shared a {X} with a friend.", "{R} compartió {X} con un amigo.", "What did the {R} share with a friend?"),
("The {R} cut a {X} into small pieces.", "{R} cortó {X} en trozos pequeños.", "What did the {R} cut into small pieces?"),
("The {R} left a {X} on the table.", "{R} dejó {X} sobre la mesa.", "What did the {R} leave on the table?")],
"animal": [
("The {R} saw a {X} near the river.", "{R} vio {X} cerca del río.", "What animal did the {R} see near the river?"),
("The {R} drew a {X} on the wall.", "{R} dibujó {X} en la pared.", "What animal did the {R} draw on the wall?"),
("The {R} fed a {X} behind the house.", "{R} dio de comer a {X} detrás de la casa.", "What animal did the {R} feed behind the house?"),
("The {R} dreamed about a {X} all night.", "{R} soñó con {X} toda la noche.", "What animal did the {R} dream about?"),
("The {R} was afraid of a {X} by the gate.", "{R} tuvo miedo de {X} junto a la puerta.", "What animal was the {R} afraid of?"),
("The {R} took a picture of a {X} at dawn.", "{R} sacó una foto de {X} al amanecer.", "What animal did the {R} take a picture of?")],
"clothing": [
("The {R} washed a {X} by hand.", "{R} lavó {X} a mano.", "What did the {R} wash by hand?"),
("The {R} wore a {X} to the party.", "{R} llevó {X} a la fiesta.", "What did the {R} wear to the party?"),
("The {R} borrowed a {X} from a cousin.", "{R} pidió prestado {X} a un primo.", "What did the {R} borrow from a cousin?"),
("The {R} mended a {X} with red thread.", "{R} remendó {X} con hilo rojo.", "What did the {R} mend with red thread?"),
("The {R} sold a {X} for very little money.", "{R} vendió {X} por muy poco dinero.", "What did the {R} sell for very little money?"),
("The {R} stained a {X} with ink.", "{R} manchó {X} con tinta.", "What did the {R} stain with ink?")],
"place": [
("The {R} hid the money in the {X}.", "{R} escondió el dinero en {X}.", "Where did the {R} hide the money?"),
("The {R} heard a strange noise in the {X}.", "{R} oyó un ruido extraño en {X}.", "Where did the {R} hear a strange noise?"),
("The {R} fell asleep in the {X}.", "{R} se durmió en {X}.", "Where did the {R} fall asleep?"),
("The {R} waited for hours in the {X}.", "{R} esperó durante horas en {X}.", "Where did the {R} wait for hours?"),
("The {R} started to cry in the {X}.", "{R} empezó a llorar en {X}.", "Where did the {R} start to cry?"),
("The {R} swept the dust in the {X}.", "{R} barrió el polvo en {X}.", "Where did the {R} sweep the dust?")],
}
TPL_SPLIT = ["train", "val", "val", "test", "test", "test"]   # shuffled per category
ROLES = """grandmother|la abuela;farmer|el granjero;neighbor|el vecino;nurse|la enfermera;teacher|la maestra;tailor|el sastre;widow|la viuda;waiter|el camarero;hunter|el cazador;lawyer|el abogado;bride|la novia;boy|el niño;twin|el gemelo;sailor|el marinero;butcher|el carnicero;thief|el ladrón;queen|la reina;king|el rey;mayor|el alcalde;maid|la criada""".split(";")
SETUP = [
("Early in the morning, the rain finally stopped.", "Muy temprano por la mañana, la lluvia por fin paró."),
("Later that day, the wind grew cold.", "Más tarde ese día, el viento se volvió frío."),
("The next evening, everyone was tired.", "La noche siguiente, todos estaban cansados."),
("A week later, the snow began to melt.", "Una semana después, la nieve empezó a derretirse."),
("At noon, the town was very quiet.", "Al mediodía, el pueblo estaba muy callado."),
("When summer came, the days were long.", "Cuando llegó el verano, los días eran largos."),
("After the storm, the sky turned clear.", "Después de la tormenta, el cielo quedó despejado."),
("That same night, the lights went out.", "Esa misma noche, las luces se apagaron."),
("Just before sunset, the crowd went away.", "Justo antes de ponerse el sol, la gente se marchó."),
("By the end of winter, things had changed.", "Al final del invierno, las cosas habían cambiado."),
("On a foggy afternoon, nobody was outside.", "Una tarde de niebla, no había nadie fuera."),
("Many months went by without any news.", "Pasaron muchos meses sin ninguna noticia.")]
CLOSE = [
("Nobody said a word about it.", "Nadie dijo una palabra sobre ello."),
("It was a small thing, but it mattered.", "Era algo pequeño, pero importaba."),
("Everyone remembered that moment for years.", "Todos recordaron ese momento durante años."),
("After that, there was only silence.", "Después de eso, solo hubo silencio."),
("It seemed like a good sign.", "Parecía una buena señal."),
("No one knew what would happen next.", "Nadie sabía qué iba a pasar luego."),
("The whole thing took only a moment.", "Todo aquello duró solo un momento."),
("Some people laughed when they heard.", "Algunas personas se rieron al enterarse."),
("It was not the first time.", "No era la primera vez."),
("Then life went on as before.", "Luego la vida siguió como antes.")]
# Cognates and Spanish loanwords that edit distance misses (audit F1, plus five the Builder added)
MANUAL_DROP = {"cave", "jacket", "market", "school", "tower", "kitchen", "goose", "hat", "donkey", "bedroom"}
N_STORIES = {"train": 40, "val": 60, "test": 120}


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()

def words(s): return re.findall(r"[a-z]+", norm(s))

def sim(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return 1 - p[-1] / max(len(a), len(b))

def contract(s): return re.sub(r"\ba el\b", "al", re.sub(r"\bde el\b", "del", s))
def cap(s): return s[0].upper() + s[1:]
def fix_a(s): return re.sub(r"\b([Aa]) (?=[aeiou])", r"\1n ", s)


def main():
    rng = random.Random(SEED)
    dropped, lex = [], {}
    for cat, blob in LEX.items():
        keep = []
        for e in blob.split(";"):
            p = e.strip().split("|")
            es_n = words(p[1])[-1]
            golds = [p[0]] + (p[2].split(",") if len(p) > 2 else [])
            # strict non-cognate: every accepted gold must differ from the Spanish noun
            if p[0] in MANUAL_DROP or any(sim(norm(g), es_n) >= 0.5 or norm(g)[:3] == es_n[:3] for g in golds):
                dropped.append((p[0], es_n)); continue
            keep.append({"en": p[0], "es": p[1], "golds": golds})
        rng.shuffle(keep)
        n = len(keep); a, b = round(n * .2), round(n * .5)
        lex[cat] = {"train": keep[:a], "val": keep[a:b], "test": keep[b:]}
    tpl = {}
    for cat, ts in TPL.items():
        sp = TPL_SPLIT[:]; rng.shuffle(sp)
        tpl[cat] = {s: [(f"{cat}{i}", t) for i, t in enumerate(ts) if sp[i] == s] for s in N_STORIES}
    roles = [r.strip().split("|") for r in ROLES]
    for r, e in roles: assert sim(r, words(e)[-1]) < 0.5, (r, e)
    golds_all = {g for c in lex.values() for s in c.values() for w in s for g in w["golds"]}
    fixed = " ".join(x for p in SETUP + CLOSE for x in p) + " " + " ".join(x for ts in TPL.values() for t in ts for x in t) + " ".join(r + " " + e for r, e in roles)
    assert not (golds_all & set(words(fixed))), golds_all & set(words(fixed))

    rows, rejects = [], 0
    for split, n in N_STORIES.items():
        made = 0
        while made < n:
            cats = rng.sample(sorted(LEX), 2)
            rs = rng.sample(roles, 4)
            ev = []
            for ci, c in enumerate(cats):
                tid, t = rng.choice(tpl[c][split])
                for wi, w in enumerate(rng.sample(lex[c][split], 2)):
                    ev.append((c, tid, t, w, rs[2 * ci + wi]))
            rng.shuffle(ev)
            su, cl = rng.sample(SETUP, 4), rng.sample(CLOSE, 4)
            events, qs = [], []
            for k, (c, tid, t, w, (ren, res)) in enumerate(ev):
                fen = fix_a(t[0].format(R=ren, X=w["en"]))
                fes = cap(contract(t[1].format(R=res, X=w["es"])))
                events.append({"en": [su[k][0], fen, cl[k][0]], "es": [su[k][1], fes, cl[k][1]]})
                qs.append({"event": k, "category": c, "template": tid, "question": t[2].format(R=ren),
                           "answer": w["en"], "answer_es": words(w["es"])[-1], "golds": w["golds"]})
            for q in qs:   # same-template partner = binding foil
                o = next(o for o in qs if o["template"] == q["template"] and o is not q)
                q["foil"], q["foil_es"] = o["golds"], o["answer_es"]
            en = " ".join(s for e in events for s in e["en"]); es = " ".join(s for e in events for s in e["es"])
            esw = set(words(es))
            if any(sim(norm(g), x) >= 0.6 for q in qs for g in q["golds"] for x in esw):
                rejects += 1; continue
            sid = f"{split}_{made:03d}"
            for q in qs: q["id"] = f"{sid}_q{q['event']}"
            rows.append({"story": sid, "split": split, "en": en, "es": es, "events": events, "questions": qs})
            made += 1
    blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n"
    (HERE / "data.jsonl").write_text(blob)
    H = lambda s: hashlib.sha256(s.encode()).hexdigest()
    meta = {"seed": SEED, "data_sha256": H(blob), "rejected_stories": rejects, "dropped_cognates": dropped, "splits": {}}
    for s in N_STORIES:
        rr = [r for r in rows if r["split"] == s]
        qq = [q for r in rr for q in r["questions"]]
        meta["splits"][s] = {"stories": len(rr), "questions": len(qq),
            "id_sha256": H("\n".join(sorted(q["id"] for q in qq))),
            "content_sha256": H("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rr)),
            "answers": {c: [w["en"] for w in lex[c][s]] for c in lex}, "templates": sorted({q["template"] for q in qq}),
            "majority_answer_rate": max(collections.Counter(q["answer"] for q in qq).values()) / len(qq)}
    A = {s: {q["answer"] for r in rows if r["split"] == s for q in r["questions"]} for s in N_STORIES}
    T = {s: set(meta["splits"][s]["templates"]) for s in N_STORIES}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not A[a] & A[b] and not T[a] & T[b]
    (HERE / "splits.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False)); print(rows[45]["en"]); print(rows[45]["es"]); print(rows[45]["questions"])


if __name__ == "__main__": main()

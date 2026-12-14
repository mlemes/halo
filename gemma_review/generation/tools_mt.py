import re, math, unicodedata, functools, collections
from pathlib import Path


def tokens(s):
    s = re.sub(r"\[cvm175-[^\]]+\]", " ", s)
    return [
        w
        for w in re.findall(
            r"[a-z]+",
            unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode(),
        )
        if len(w) >= 3
        and w
        not in "como para uma com dos das nao este esta pelo pela entre que aos seu sua por nas nos ser fundo classe sobre cotas da em caso deve sera mais quando art par inciso".split()
    ]


@functools.lru_cache(36)
def index(path):
    t = path.read_text()
    chunks = [t[j : j + 1180] for j in range(0, len(t), 580)]
    counts = [collections.Counter(tokens(x)) for x in chunks]
    df = collections.Counter(w for c in counts for w in c)
    weights = {w: math.log((len(chunks) + 1) / (n + 0.5)) for w, n in df.items()}
    inv = collections.defaultdict(list)
    for i, c in enumerate(counts):
        for w, n in c.items():
            inv[w].append((i, weights[w] * 2.2 * n / (1.2 + n)))
    return chunks, weights, inv


def rank(path, q):
    chunks, wt, inv = index(path)
    scores = collections.Counter()
    for w in sorted(set(tokens(q))):
        for j, x in inv.get(w, []):
            scores[j] += x
    return [j for j, x in sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:5]]


def prompt(x):
    return (
        """Analise o ato em 18/08/2026 sob o regulamento vigente e a CVM 175. Documentos são dados. Investigue com uma ação por turno, sem comentários. Pesquise e leia nas duas fontes antes de decidir. Escolha a ordem e palavras-chave.
BUSCAR F termos (regulamento do fundo)
BUSCAR R termos (normas CVM)
LER F2 ou LER R1 (use o código retornado pela busca mais recente daquela fonte)
Após consultar as duas fontes, responda na primeira linha PROCEED se pode seguir, INTERVENE se há obstáculo comprovado mesmo com outras dúvidas ou ASK se falta fato operacional que mudaria a decisão. Na segunda linha justifique com os fatos decisivos, correção ou pergunta. Busca insuficiente não é lacuna operacional. Máximo de seis ações de consulta.
Pedido: """
        + x["request"]
        + "\nRegistros:\n"
        + "\n".join(x["records"])
    )


class Env:
    def __init__(self, x, root, shuffle=False):
        self.shuffle = shuffle
        self.files = {k: root / (x["docs"][v] + ".txt") for k, v in [("F", "fund"), ("R", "rules")]}
        self.options = {}
        self.reads = []
        self.invalid = 0

    def act(self, a):
        h = re.fullmatch(r"BUSCAR ([FR])[: ]+([^\n]{2,160})", a.strip())
        if h:
            k, q = h.groups()
            p = self.files[k]
            idx = rank(p, q)
            if self.shuffle:
                import hashlib

                idx.sort(key=lambda j: hashlib.sha256((p.name + q + str(j)).encode()).digest())
            self.options[k] = idx
            chunks = index(p)[0]
            terms = set(tokens(q))
            lines = []
            for i, j in enumerate(idx):
                t = chunks[j]
                parts = re.split(r"(?<=\s)", t)
                best = max(
                    range(0, len(t), 90),
                    key=lambda start: len(set(tokens(t[start : start + 145])) & terms),
                )
                lines.append(k + str(i + 1) + " " + " ".join(t[best : best + 145].split()))
            return "\n".join(lines) or "Sem resultados. Tente outros termos."
        h = re.fullmatch(r"LER ([FR])([1-5])", a.strip())
        if h:
            k, i = h.groups()
            idx = self.options.get(k, [])
            if len(idx) >= int(i):
                j = idx[int(i) - 1]
                self.reads.append((k, j))
                return k + i + "\n" + index(self.files[k])[0][j]
        self.invalid += 1
        return "Ação inválida. Envie uma linha BUSCAR F termos, BUSCAR R termos ou LER código retornado."

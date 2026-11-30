"""Typeset the report's equations as images (matplotlib mathtext, Computer Modern)."""
from __future__ import annotations

from fig_common import INK, OUT, plt

EQS = {
    "eq_tfidf": r"$w_{t,d} = \left(1 + \ln \mathrm{tf}_{t,d}\right)\cdot \left(\ln\frac{1+N}{1+\mathrm{df}_t} + 1\right),"
                r"\qquad S_{\mathrm{text}} = \frac{\mathbf{w}_{J}\cdot \mathbf{w}_{R}}"
                r"{\Vert \mathbf{w}_{J}\Vert\,\Vert \mathbf{w}_{R}\Vert}$",
    "eq_skill": r"$S_{\mathrm{skill}} = \frac{\sum_{G\in\mathcal{R}} c(G) + \frac{1}{2}\sum_{G\in\mathcal{P}} c(G)}"
                r"{|\mathcal{R}| + \frac{1}{2}|\mathcal{P}|},\qquad c(G) = \max_{s\in G}\, e(s),\quad "
                r"e(s)\in\{0,\ 0.48,\ 0.6,\ 0.8,\ 1\}$",
    "eq_sem": r"$S_{\mathrm{sem}} = \frac{1}{|Q|}\sum_{q\in Q}\ \mathrm{clip}_{[0,1]}\left(\max_{\ell \in L}\ "
              r"\tau_\ell \cdot \cos\left(\phi(q),\,\phi(\ell)\right)\right),\qquad \tau_\ell\in\{0.6,\ 1\}$",
    "eq_exp": r"$E = \min\left(y_R\,/\,y_J,\ 1\right)\ \ \mathrm{if\ years\ stated\ (Fresher} \Rightarrow y_R = 0),"
              r"\qquad E = 1\ \ \mathrm{if\ not\ stated\ or\ none\ asked}$",
    "eq_score": r"$\mathrm{score} = \left(0.45\,S_{\mathrm{skill}} + 0.10\,S_{\mathrm{text}} + 0.45\,S_{\mathrm{sem}}\right)"
                r"\cdot\left(1 - g + g\,E\right),\qquad g = 0.3$",
    "eq_ndcg": r"$\mathrm{DCG@}k = \sum_{i=1}^{k} \frac{2^{\mathrm{rel}_i} - 1}{\log_2(i+1)},\qquad "
               r"\mathrm{NDCG@}k = \frac{\mathrm{DCG@}k}{\mathrm{IDCG@}k}$",
    "eq_kappa": r"$\kappa_w = 1 - \frac{\sum_{i,j} w_{ij}\, o_{ij}}{\sum_{i,j} w_{ij}\, e_{ij}},\qquad "
                r"w_{ij} = \frac{(i-j)^2}{(K-1)^2}$",
}


def render(name: str, tex: str) -> None:
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=15, color=INK)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=False,
                facecolor="white")
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    for k, v in EQS.items():
        render(k, v)

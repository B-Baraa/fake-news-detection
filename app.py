"""Détecteur de fake news - application Gradio.
Lancer : pip install -r requirements.txt  puis  python app.py
(le fichier modele_fake_news.joblib doit être dans le même dossier)
"""
import os
import re
from functools import lru_cache

import gradio as gr
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for ressource in ('stopwords', 'wordnet', 'omw-1.4'):
    nltk.download(ressource, quiet=True)

# Signatures de source (fuite de données) et éléments inutiles à supprimer
MOTIF_ENTETE = re.compile(r'^.{0,120}?\(reuters\)\s*[-–—]*', re.I)   # « WASHINGTON (Reuters) - »
MOIS = r'(?:january|february|march|april|may|june|july|august|september|october|november|december)'
MOTIFS = [re.compile(p, re.I) for p in [
    r'\breuters\b',
    r'https?://\S+|www\.\S+|pic\.twitter\.com/\S+',                              # liens
    r'[—–-]\s*[^—–\n]{0,60}?\(@\w+\)\s*' + MOIS + r'\s+\d{1,2},?\s*\d{4}',      # signature d'un tweet intégré
    r'@\w+',                                                                     # comptes Twitter
    r'featured\s+(?:image|photo)[^.]*(?:\.|$)',                                  # crédits photo
    r'(?:image|photo)\s+(?:via|by|credit)[^.]*(?:\.|$)',
    r'getty\s*images?',
    r'21st\s*century\s*wire|21wire',
    r'read\s+(?:more|the\s+(?:rest|entire|full|whole)\s+(?:story|article))\s*:?',
    r'[\[\(]\s*(?:video|image|tweet)s?\s*[\]\)]',                                # [VIDEO], (IMAGE)…
]]

MOTS_VIDES = set(stopwords.words('english')) | {'via', 'video'}
lemmatiseur = WordNetLemmatizer()

@lru_cache(maxsize=300_000)
def lemme(mot):
    return mot if mot == 'isis' else lemmatiseur.lemmatize(mot)

def nettoyer(titre, texte):
    """Titre + texte -> suite de lemmes en minuscules, sans signatures de source."""
    s = str(titre or '') + ' ' + MOTIF_ENTETE.sub(' ', str(texte or ''))
    for motif in MOTIFS:
        s = motif.sub(' ', s)
    s = re.sub(r'[^a-z]+', ' ', s.lower())          # ne garder que les lettres
    return ' '.join(lemme(m) for m in s.split() if len(m) > 2 and m not in MOTS_VIDES)

paquet = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modele_fake_news.joblib'))
tfidf, modele = paquet['tfidf'], paquet['modele']


def predire(titre, texte):
    """Retourne la probabilité « fausse » et les mots qui ont le plus pesé."""
    propre = nettoyer(titre, texte)
    x = tfidf.transform([propre]).tocoo()
    if x.nnz == 0:                                   # aucun mot connu
        return None
    p_faux = min(max(float(modele.predict_proba(x)[0, 1]), 0.001), 0.999)   # jamais 0 % ni 100 %
    poids_svm = modele.calibrated_classifiers_[0].estimator.coef_[0]
    noms = tfidf.get_feature_names_out()
    apports = sorted(((noms[j], float(v * poids_svm[j])) for j, v in zip(x.col, x.data)),
                     key=lambda t: -abs(t[1]))[:8]
    mots = [[m, round(a, 3), 'Fausse' if a > 0 else 'Vraie'] for m, a in apports]
    return {'p_faux': p_faux, 'mots': mots, 'nb_mots': len(propre.split())}

def analyser(titre, texte):
    r = predire(titre, texte)
    if r is None:
        return None, [['-', '-', '-']], '⚠️ Aucun mot reconnu : saisissez un article **en anglais**.'
    verdict = {'Fausse information': r['p_faux'], 'Vraie information': 1 - r['p_faux']}
    alerte = '⚠️ Texte très court : le résultat est peu fiable.' if r['nb_mots'] < 40 else ''
    return verdict, r['mots'], alerte

with gr.Blocks(title='Détecteur de fake news') as demo:
    gr.Markdown("# 📰 Détecteur de fake news\nCollez un article **en anglais**. Le modèle juge le "
                "**style d'écriture** : il ne vérifie pas les faits. Le pourcentage mesure la ressemblance "
                "avec les articles d'entraînement, pas la probabilité que les faits soient vrais.")
    titre = gr.Textbox(label='Titre (facultatif)')
    texte = gr.Textbox(label="Texte de l'article", lines=10)
    bouton = gr.Button('Analyser', variant='primary')
    verdict = gr.Label(label='Verdict')
    alerte = gr.Markdown()
    mots = gr.Dataframe(headers=['Mot', 'Poids', 'Pousse vers'], label='Mots les plus influents')
    bouton.click(analyser, [titre, texte], [verdict, mots, alerte])
    gr.Examples([
        ['Senate panel approves budget plan', 'WASHINGTON - A Senate committee on Tuesday approved a budget plan, a spokesman said. Republican lawmakers told reporters they expected a vote on Thursday.'],
        ['BREAKING: You will not believe what this mayor just did!', 'This is absolutely disgusting. Watch as the liberal media completely ignores the story. Share this before they delete it!'],
        ['Officials say the Moon is made of cheese', 'WASHINGTON - The Moon is made entirely of cheese, government officials said on Wednesday. A spokesman told reporters that the administration expects to release a detailed report on Friday.'],
        ['City opens new library', 'The new public library opened this week in the city centre. Residents can borrow books, use computers and attend free workshops for children and adults.'],
    ], inputs=[titre, texte])

if __name__ == '__main__':
    demo.launch()

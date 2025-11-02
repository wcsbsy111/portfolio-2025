import pandas as pd
import os
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def sentence_list(text):
    return [s.strip() for s in re.split(r'[.!?]', text) if len(s.strip()) > 0]

def vader_score_mean(sent_list):
    if not sent_list:
        return None
    sia = SentimentIntensityAnalyzer()
    scores = []
    for s in sent_list:
        ss = sia.polarity_scores(s)['compound']
        scores.append(ss)
    return sum(scores) / len(scores) if scores else None

def contains_keyword(text, keywords):
    text = text.lower()
    return any(k in text for k in keywords)

def main():
    INPUT_PATH = os.path.expanduser("~/Desktop/JobLeads Reviews _ Read Customer Service Reviews of www.jobleads.com.xlsx")
    OUTPUT_PATH = os.path.expanduser("~/Desktop/JobLeads_Reviews_Sentiment_Aspects.xlsx")
    text_col = 'cds_typography_appearancedefault_dd9b51'

    df = pd.read_excel(INPUT_PATH)
    df['clean_content'] = df[text_col].apply(clean_text)
    df['_sentences'] = df['clean_content'].apply(sentence_list)

    aspect_keywords = {
        'functionality': ['feature', 'bug', 'tool', 'option', 'function'],
        'usability': ['easy', 'interface', 'intuitive', 'navigation', 'use'],
        'customer_service': ['support', 'help', 'service', 'response', 'agent'],
        'responsiveness': ['speed', 'delay', 'time', 'slow', 'quick'],
        'ui_design': ['ui', 'design', 'layout', 'visual', 'appearance'],
        'login_experience': ['login', 'password', 'access', 'sign', 'account'],
        'notification': ['notification', 'email', 'message', 'alert']
    }

    intent_keywords = {
        'complaint': ['bad', 'worst', 'hate', 'issue', 'problem', 'terrible'],
        'suggestion': ['should', 'could', 'improve', 'wish', 'recommend'],
        'praise': ['love', 'great', 'awesome', 'excellent', 'amazing']
    }

    for aspect, kws in aspect_keywords.items():
        def aspect_score_fn(sent_list):
            selected = [s for s in sent_list if contains_keyword(s, kws)]
            return vader_score_mean(selected)
        df[aspect + "_score"] = df['_sentences'].apply(aspect_score_fn)

    for intent, kws in intent_keywords.items():
        def intent_score_fn(sent_list):
            selected = [s for s in sent_list if contains_keyword(s, kws)]
            return vader_score_mean(selected)
        df[intent + "_score"] = df['_sentences'].apply(intent_score_fn)

    df['overall_score'] = df['_sentences'].apply(lambda sents: vader_score_mean(sents))
    df.drop(columns=['_sentences'], inplace=True)

    aspect_cols = [k + "_score" for k in aspect_keywords.keys()]
    intent_cols = [k + "_score" for k in intent_keywords.keys()]
    cols_order = [text_col, 'clean_content', 'overall_score'] + aspect_cols + intent_cols
    cols_order = [c for c in cols_order if c in df.columns]

    df.to_excel(OUTPUT_PATH, index=False, columns=cols_order)
    print("Saved result to:", OUTPUT_PATH)

if __name__ == "__main__":
    main()

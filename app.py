import streamlit as st
import pickle
import string
import re
import html # Import html for escaping
import google.generativeai as genai # Import Gemini
import pandas as pd # NEW: For session dashboard chart
from nltk.stem.porter import PorterStemmer

# --- NEW: Gemini API Key & Configuration ---
# WARNING: Do not hardcode API keys in production. Use st.secrets.
# Using the key provided by the user for this demo.
GEMINI_API_KEY = "AIzaSyB0ZNJ-4AG1CAi7uroV_y1dUFJ0RwCoaKQ"

try:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')
    gemini_enabled = True
except Exception as e:
    gemini_enabled = False
    # We'll show an error in the sidebar
    
# --- STATIC ASSETS (To avoid NLTK LookupError) ---

# Standard English Stop Words list (hardcoded to ensure no dependency on nltk.download)
STATIC_STOP_WORDS_LIST = [
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", 
    "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 
    'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 
    'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 
    'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 
    'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 
    'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 
    'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 
    'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 
    'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', 
    "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', 
    "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 
    'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
]

# --- NEW: Top Spam Keywords (Stemmed) ---
# Derived from the user's word cloud, then stemmed to match the preprocessor
TOP_SPAM_KEYWORDS = {
    'free', 'call', 'txt', 'repli', 'prize', 'urgent', 'claim', 'mobil', 
    'winner', 'cash', 'send', 'award', 'collect', 'stop'
}


# Convert the list to a set for O(1) average-case lookup time
GLOBAL_STOP_WORDS_SET = set(STATIC_STOP_WORDS_LIST)
# Initialize stemmer globally
ps = PorterStemmer()


# --- 1. Load Assets (Vectorizer and Model) ---

@st.cache_resource
def initialize_nltk_and_load_assets():
    """Initializes NLTK resources and loads model/vectorizer only once."""
    
    try:
        # Load the fitted TF-IDF Vectorizer
        with open('vectorizer.pkl', 'rb') as file:
            tfidf = pickle.load(file)
        
        # Load the trained Multinomial Naive Bayes model
        with open('model_mnb.pkl', 'rb') as file:
            model = pickle.load(file)
            
        return tfidf, model
        
    except FileNotFoundError:
        st.error(
            "🛑 Model Files Not Found! Please ensure 'vectorizer.pkl' and 'model_mnb.pkl' "
            "are in the same directory as this app.py file."
        )
        return None, None
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
        return None, None

# Load assets and check for success
tfidf, model = initialize_nltk_and_load_assets()

# If loading failed, stop the application execution
if tfidf is None or model is None:
    st.stop()


# --- 2. Preprocessing & Analysis Functions ---

def transform_text(text):
    """
    Applies the *exact* preprocessing steps used during model training.
    
    This function was corrected to match the training pipeline:
    1. Lowercase
    2. Tokenize (split by space)
    3. Remove any token that is *not* purely alphanumeric (e.g., "prize!" is DISCARDED)
    4. Remove stop words
    5. Stem
    """
    # 1. Lowercase: Convert all text to lowercase
    text = text.lower()
    
    # 2. Tokenize: Split the text into a list of words
    tokens = text.split()
    
    # 3. Remove non-alphanumeric tokens:
    # This is the specific logic from training. It keeps *only* words
    # that are purely letters and numbers (e.g., "prize!" is removed).
    alphanum_tokens = []
    for token in tokens:
        if token.isalnum():
            alphanum_tokens.append(token)
    
    # 4. Remove stop words:
    # Use a copy of the list (alphanum_tokens[:]) to safely iterate
    # while building a new list.
    filtered_tokens = []
    for token in alphanum_tokens:
        if token not in GLOBAL_STOP_WORDS_SET:
            filtered_tokens.append(token)
            
    # 5. Apply stemming: Reduce words to their root form (e.g., "running" -> "run")
    stemmed_tokens = []
    for token in filtered_tokens:
        stemmed_tokens.append(ps.stem(token))

    # Join the processed tokens back into a single string
    return " ".join(stemmed_tokens)

# --- NEW: Metadata Analysis Function ---
def analyze_metadata(text):
    """Analyzes the raw text for spam-like metadata features."""
    word_count = len(text.split())
    # Find words with 2 or more consecutive uppercase letters
    all_caps_count = len(re.findall(r'\b[A-Z]{2,}\b', text))
    # Find http/https or www links
    links = re.findall(r'(https?://\S+|www\.\S+\.\S+)', text)
    links_count = len(links)
    # Count common spam-related special chars
    special_chars_count = len(re.findall(r'[!$£%*#&]', text))
    
    return {
        "word_count": word_count,
        "all_caps_count": all_caps_count,
        "links_count": links_count,
        "special_chars_count": special_chars_count,
        "links": links # NEW: Return the actual links
    }

# --- NEW: Text Highlighting Function (BUG FIXED) ---
def highlight_text(raw_text, found_keywords):
    """Highlights suspicious keywords in the original text, preserving whitespace."""
    # Split text while preserving whitespace (spaces, newlines)
    words_and_spaces = re.split(r'(\s+)', raw_text) 
    highlighted_html = ""
    
    for item in words_and_spaces:
        if not item.strip(): # if it's just whitespace
            highlighted_html += item.replace('\n', '<br>')
            continue
        
        # --- FIX: Only escape < and > to prevent HTML bugs ---
        # This avoids the &#x27; error from html.escape()
        safe_item = item.replace('<', '&lt;').replace('>', '&gt;')
        
        # This is a word. Check if its stem is a spam keyword.
        word_to_check = item.strip(string.punctuation).lower()
        if not word_to_check: # Handle case of just punctuation
             highlighted_html += safe_item # Add the escaped item
             continue
             
        stemmed_word = ps.stem(word_to_check)
        
        if stemmed_word in found_keywords:
            # Wrap the *escaped* item in a spam span
            highlighted_html += f'<span class="highlight-spam">{safe_item}</span>'
        else:
            highlighted_html += safe_item # Add the escaped item
            
    return highlighted_html

# --- NEW: Gemini API Function for Link Scanning ---
@st.cache_data(show_spinner=False)
def get_gemini_link_analysis(links):
    """Calls Gemini to analyze a list of URLs for threats."""
    if not gemini_enabled:
        return "Gemini AI is not configured. Please check your API key."
    try:
        # Create a formatted list of links
        link_list_str = "\n".join(f"- `{link}`" for link in links)
        
        prompt = f"""
        You are a cybersecurity URL analyst. The user has extracted the following links from a suspicious message. 
        Analyze each link one by one and state if it is 'SAFE', 'SUSPICIOUS' (e.g., URL shortener, unknown domain), or 'MALICIOUS' (e.g., known phishing, malware domain).
        Provide a brief, one-sentence explanation for your verdict on each link.

        LINKS TO ANALYZE:
        {link_list_str}
        
        Return your analysis as a bulleted list.
        """
        response = gemini_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error analyzing links with Gemini: {str(e)}"

# --- 3. Streamlit UI Setup (Dark Theme with Neon - PRODUCTION REFACTOR) ---

# Set wide page configuration
st.set_page_config(layout="wide", page_title="Mail Spam Detector") # RENAMED

# Define Neon Color (Electric Cyan)
NEON_COLOR = "#00CFFF" # UPDATED: Softer, more professional neon

# Enhanced Dark Theme CSS Styling with Neon Effects
st.markdown(
    f"""
    <style>
    /* --- Remove Streamlit's default top padding --- */
    .main .block-container {{
        padding-top: 2rem; /* Reduce from default (e.g., 5rem) */
        padding-bottom: 2rem;
    }}

    /* Main Background: Deep Dark Theme */
    .stApp {{
        background-color: #0d1117; /* GitHub Dark Theme Background */
        color: #c9d1d9; /* Light gray text */
        /* NEW: Professional Font Stack */
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }}
    
    /* --- Main container for centering --- */
    .main-container {{
        max-width: 900px;
        margin: 0 auto;
        padding-top: 0rem; 
    }}
    
    /* Custom Header Style: Neon Glow (Now centered) */
    .main-header {{
        font-size: 2.5rem; 
        color: {NEON_COLOR}; /* Neon Cyan */
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 10px {NEON_COLOR}, 0 0 20px {NEON_COLOR}; /* Neon Glow Effect */
    }}
    .sub-header {{
        text-align: center; 
        margin-bottom: 2rem; 
        color: #a0a0a0;
        font-size: 1.1rem;
    }}
    
    /* --- UPDATED: Container Border Styling --- */
    .stContainer {{
        border: 1px solid #30363d !important;
        border-radius: 12px;
        /* NEW: Softer glow */
        box-shadow: 0 0 20px rgba(0, 207, 255, 0.1);
        border-top: 2px solid {NEON_COLOR} !important;
        margin-bottom: 2rem; /* Add spacing between containers */
    }}
    
    /* Text Area Styling */
    textarea {{
        background-color: #1e1e1e !important; /* Slightly lighter dark background for input */
        color: #FFFFFF !important; /* White text in input */
        border: 1px solid #30363d;
    }}
    
    /* --- PRODUCTION-READY BUTTON STYLES (PURE CSS) --- */
    
    /* 1. Main "ANALYZE" Button (Primary) */
    /* Targets the primary button in the first container */
    .stContainer:nth-of-type(1) .stButton>button:not([kind="secondary"]) {{
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        background-color: #1e1e1e; /* Dark button base */
        color: {NEON_COLOR}; /* Neon text */
        padding: 12px 0; /* Made slightly larger */
        transition: all 0.3s ease;
        border: 2px solid {NEON_COLOR}; /* Neon border */
        box-shadow: 0 0 8px {NEON_COLOR}, 0 0 12px rgba(0, 207, 255, 0.5);
        animation: pulse-neon 2s infinite; 
    }}
    .stContainer:nth-of-type(1) .stButton>button:not([kind="secondary"]):hover {{
        background-color: {NEON_COLOR}; /* Fill with neon color on hover */
        color: #0d1117; /* Dark text on hover */
        box-shadow: 0 0 10px {NEON_COLOR}, 0 0 20px {NEON_COLOR}, 0 0 40px {NEON_COLOR};
        animation: none; /* Stop pulsing on hover */
    }}
    
    /* 2. Main "Clear" Button (Secondary) */
    /* Targets the secondary button in the first container */
    .stContainer:nth-of-type(1) .stButton>button[kind="secondary"] {{
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        background-color: #30363d; /* Dark grey */
        color: #c9d1d9; /* Light gray text */
        padding: 12px 0;
        transition: all 0.3s ease;
        border: 1px solid #c9d1d9;
    }}
    .stContainer:nth-of-type(1) .stButton>button[kind="secondary"]:hover {{
        background-color: #c9d1d9;
        color: #30363d;
        border-color: #c9d1d9;
    }}

    /* 3. Sample "Ham" Buttons (Secondary) */
    /* Targets secondary buttons in the 1st column of the 2nd container */
    .stContainer:nth-of-type(2) div[data-testid="column"]:nth-of-type(1) .stButton>button[kind="secondary"] {{
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        background-color: #1e1e1e;
        padding: 10px 0;
        transition: all 0.3s ease;
        border: 2px solid #00FF00; /* Neon Green */
        color: #66FF66;
    }}
    .stContainer:nth-of-type(2) div[data-testid="column"]:nth-of-type(1) .stButton>button[kind="secondary"]:hover {{
        background-color: #00FF00;
        color: #002b00;
        box-shadow: 0 0 10px #00FF00, 0 0 20px #00FF00;
    }}
    
    /* 4. Sample "Spam" Buttons (Secondary) */
    /* Targets secondary buttons in the 2nd column of the 2nd container */
    .stContainer:nth-of-type(2) div[data-testid="column"]:nth-of-type(2) .stButton>button[kind="secondary"] {{
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        background-color: #1e1e1e;
        padding: 10px 0;
        transition: all 0.3s ease;
        border: 2px solid #FF0000; /* Neon Red */
        color: #FF6666;
    }}
    .stContainer:nth-of-type(2) div[data-testid="column"]:nth-of-type(2) .stButton>button[kind="secondary"]:hover {{
        background-color: #FF0000;
        color: #2b0000;
        box-shadow: 0 0 10px #FF0000, 0 0 20px #FF0000;
    }}
    
    /* --- NEW: Gemini "Scan Links" Button Styling (Pure CSS) --- */
    /* Targets the primary button *after* the first container */
    .stContainer:nth-of-type(1) ~ .stButton>button[kind="primary"] {{
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 0;
        transition: all 0.3s ease;
        border: 2px solid {NEON_COLOR};
        background-color: transparent; /* Outline button */
        color: {NEON_COLOR};
        margin-top: 1rem;
    }}
    .stContainer:nth-of-type(1) ~ .stButton>button[kind="primary"]:hover {{
        background-color: {NEON_COLOR};
        color: #0d1117;
        box-shadow: 0 0 10px {NEON_COLOR}, 0 0 20px {NEON_COLOR};
    }}
    
    /* Pulse Animation */
    @keyframes pulse-neon {{
        0% {{ box-shadow: 0 0 8px {NEON_COLOR}, 0 0 12px rgba(0, 207, 255, 0.5); }}
        50% {{ box-shadow: 0 0 12px {NEON_COLOR}, 0 0 20px rgba(0, 207, 255, 0.8); }}
        100% {{ box-shadow: 0 0 8px {NEON_COLOR}, 0 0 12px rgba(0, 207, 255, 0.5); }}
    }}
    
    /* --- NEW: Annotated Text Box Styling --- */
    .annotated-text-box {{
        background-color: #0d1117; /* Darkest bg */
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 10px;
        font-family: monospace;
        font-size: 0.9rem;
        max-height: 150px;
        overflow-y: auto;
        color: #c9d1d9; /* Default text color */
        line-height: 1.4;
    }}
    .highlight-spam {{
        color: #FF6666; /* Neon Red */
        background-color: rgba(255, 102, 102, 0.15);
        padding: 1px 3px;
        border-radius: 3px;
        font-weight: bold;
    }}
    
    /* --- NEW: Gemini Link Analysis Box --- */
    .gemini-response-box {{
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 15px;
        margin-top: 1rem;
        background-color: #161b22;
        border-left: 4px solid {NEON_COLOR};
    }}
    .gemini-response-box .metadata-header {{
        margin-bottom: 10px;
        font-size: 1.1rem;
        font-weight: 600;
        color: {NEON_COLOR};
    }}
    
    /* --- Placeholder for result box --- */
    /* This targets the st.empty() container */
    .stEmpty {{
        /* Reserves space to prevent layout shift when result appears */
        min-height: 60px; /* Adjusted for native st.success/error height */
        display: block;
        margin-top: 20px; /* Spacing between button and result area */
    }}
    
    /* Sidebar Styling */
    .css-1lcbmhc {{
        background-color: #1e1e1e; /* Darker sidebar */
        border-right: 1px solid #30363d;
    }}
    .css-1lcbmhc .stMarkdown h1 {{ /* Sidebar headers */
        color: {NEON_COLOR}; 
    }}
    
    /* Animation for results */
    @keyframes fadeIn {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}
    
    .keywords {{
        font-size: 0.9rem;
        color: #FF6666;
        font-family: monospace;
        text-align: right;
    }}
    .metadata-header {{
        font-size: 1.1rem;
        font-weight: 600;
        color: #c9d1d9;
        margin-bottom: 10px;
    }}
    
    /* --- NEW: Session Expander Styling --- */
    .stExpander {{
        border: 1px solid #30363d !important;
        border-radius: 12px !important;
        box-shadow: 0 0 20px rgba(0, 207, 255, 0.1);
        border-top: 2px solid {NEON_COLOR} !important;
        margin-bottom: 2rem;
    }}
    .stExpander>summary {{ /* The expander header */
        font-weight: 600;
        font-size: 1.1rem;
    }}
    .stExpander .stMetric {{ /* Session metrics */
        background-color: #161b22;
        border-radius: 8px;
        padding: 10px;
    }}
    </style>
    """, unsafe_allow_html=True
)

# --- 4. Initialize Session State ---
# This is needed to programmatically update the text area
if 'sms_input' not in st.session_state:
    st.session_state.sms_input = ""
# NEW: Add state for chatbot history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
# NEW: Add state for analysis history (Feature 3)
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
# NEW: Add state for last scanned links (Feature 1)
if 'last_scanned_links' not in st.session_state:
    st.session_state.last_scanned_links = []
# --- NEW: State for link analysis response ---
if 'link_analysis_response' not in st.session_state:
    st.session_state.link_analysis_response = None


# --- 5. Define Sample Data and Callbacks ---

HAM_SAMPLE_1 = "Hi Alex, just wanted to confirm our meeting for tomorrow at 10:30 AM. I've booked the conference room. Please let me know if you need me to bring the project proposal printouts. See you then!"
HAM_SAMPLE_2 = "Hey, are you still coming over to watch the game tonight? I'm ordering pizza around 7. Let me know what toppings you want. Also, don't forget to bring the HDMI cable if you have it."
HAM_SAMPLE_3 = "Quick update: The project proposal has been approved by the client. They had a few minor notes, but nothing major. Let's schedule a brief sync tomorrow to discuss the next steps. Great work, team!"
SPAM_SAMPLE_1 = "Congratulations! You've been selected as a winner for our $1,000,000 cash prize giveaway. To claim your reward, you MUST click this link and verify your identity within 24 hours. This is not a drill! Click here: http://bit.ly/claim-now-win"
SPAM_SAMPLE_2 = "URGENT: Your account has been flagged for a security breach. Immediate action is required. Please log in to our secure portal at www.secure-bank-update.com to prevent account suspension. Failure to comply will result in permanent loss of access."
SPAM_SAMPLE_3 = "URGENT call free 1800222 12hr to claim your FREE prize You are our lucky winner for this week txt reply to 99999 to collect your FREE award We await your call to send your FREE mobil phone"

def load_sample(sample_text):
    """Callback function to update the text area's state."""
    st.session_state.sms_input = sample_text
    st.session_state.last_scanned_links = [] # Clear old links
    st.session_state.link_analysis_response = None # Clear old response

# --- NEW: Callback for the Clear button ---
def clear_text():
    """Callback function to clear the text area's state."""
    st.session_state.sms_input = ""
    st.session_state.last_scanned_links = [] # Clear old links
    st.session_state.link_analysis_response = None # Clear old response
    # We will clear placeholders in the main script logic

# --- 6. Main UI Layout (RE-ORDERED & WRAPPED) ---

# NEW: Start of the main container for centering
st.markdown('<div class="main-container">', unsafe_allow_html=True)

# --- UPDATED: New Header (Fixed typo) ---
st.markdown(
    """
    <div class="main-header">
        ✉️ Mail Spam Detector ✉️
    </div>
    <div class="sub-header">
        Real-Time Mail Classification using Multinomial Naive Bayes
    </div>
    """, 
    unsafe_allow_html=True
)

# Main container for input and button
with st.container(border=True):
    st.text_area("Paste the Email/SMS Content Here:", height=250, key="sms_input")
    
    # --- UPDATED: Button Layout and Logic ---
    
    # 1. Define buttons in columns
    col1_btn, col2_btn = st.columns([3, 1]) # 3:1 ratio
    
    with col1_btn:
        analyze_button = st.button("ANALYZE MAIL", use_container_width=True, help="Click to classify the text as Ham or Spam")
    
    with col2_btn:
        # --- FIXED: Use the on_click callback ---
        clear_button = st.button("Clear", use_container_width=True, type="secondary", help="Clear the text area", on_click=clear_text)

    # 2. Define the placeholders for results
    result_placeholder = st.empty()
    metadata_placeholder = st.container() # NEW: Use a container, not empty
    link_analysis_placeholder = st.empty() # NEW: For Feature 1
    
    # 3. Handle "Clear" button logic
    if clear_button:
        # Manually clear the placeholders when clear is clicked
        result_placeholder.empty()
        metadata_placeholder.empty()
        link_analysis_placeholder.empty()

    # 4. Handle "Analyze" button logic
    if analyze_button:
        # Clear previous results first
        result_placeholder.empty()
        metadata_placeholder.empty()
        link_analysis_placeholder.empty()
        st.session_state.last_scanned_links = []
        st.session_state.link_analysis_response = None # Clear old response
        
        if not st.session_state.sms_input.strip():
            # --- UPDATED: Use native st.warning ---
            result_placeholder.warning("Please paste some text content or load a sample to analyze.")
        else:
            try:
                with st.spinner('Analyzing content...'):
                    # --- NEW: Get metadata from RAW text ---
                    metadata = analyze_metadata(st.session_state.sms_input)
                    
                    # 1. Preprocess text for the model
                    transformed_sms = transform_text(st.session_state.sms_input)
                    
                    # --- NEW: Find matching spam keywords ---
                    processed_tokens = set(transformed_sms.split())
                    found_keywords = processed_tokens.intersection(TOP_SPAM_KEYWORDS)
                    
                    # --- NEW: Get highlighted text (only if needed) ---
                    highlighted_html_text = ""
                    if found_keywords:
                        highlighted_html_text = highlight_text(st.session_state.sms_input, found_keywords)
                    
                    # --- BUG FIX: Use emojis in labels, not delta_color ---
                    caps_label = "All-Caps Words ⚠️" if metadata['all_caps_count'] > 2 else ("All-Caps Words 🟡" if metadata['all_caps_count'] > 0 else "All-Caps Words")
                    links_label = "Links Found 🛑" if metadata['links_count'] > 0 else "Links Found"
                    special_label = "Spammy Chars ⚠️" if metadata['special_chars_count'] > 5 else ("Spammy Chars 🟡" if metadata['special_chars_count'] > 2 else "Spammy Chars (!, $, £, %)")
                    
                    prediction = 0 # Default to Ham
                    confidence = 100.0 # Default confidence
                    analysis_result = {'type': 'ham', 'confidence': confidence, 'text': st.session_state.sms_input}
                    
                    # Handle edge case where input is only stop words/punctuation
                    if not transformed_sms:
                        # --- UPDATED: Use native st.success ---
                        result_placeholder.success("✅ HAM (LEGITIMATE) - 100% Confidence")
                        st.toast('Message is Clean!', icon='✨')
                        analysis_result = {'type': 'ham', 'confidence': 100.0, 'text': st.session_state.sms_input}
                    else:
                        # 2. Vectorize
                        vector_input = tfidf.transform([transformed_sms])
    
                        # 3. Predict probability ---
                        prediction_proba = model.predict_proba(vector_input)
                        prediction = prediction_proba.argmax()
                        confidence = prediction_proba.max() * 100
    
                        # 4. Display Result
                        if prediction == 1:
                            # --- UPDATED: Use native st.error with confidence ---
                            result_placeholder.error(f"⚠️ SPAM DETECTED ⚠️ ({confidence:.2f}% Confident)")
                            st.toast('Spam Alert!', icon='🚨')
                            analysis_result = {'type': 'spam', 'confidence': confidence, 'text': st.session_state.sms_input}
                        else:
                            # --- UPDATED: Use native st.success with confidence ---
                            result_placeholder.success(f"✅ HAM (LEGITIMATE) ({confidence:.2f}% Confident)")
                            st.toast('Message is Clean!', icon='✨')
                            analysis_result = {'type': 'ham', 'confidence': confidence, 'text': st.session_state.sms_input}
                    
                    # --- NEW: Add to session history (Feature 3) ---
                    st.session_state.analysis_history.append(analysis_result)
                    
                    # --- NEW: Store links if found (Feature 1) ---
                    if metadata['links_count'] > 0:
                        st.session_state.last_scanned_links = metadata['links']
                    
                    # --- RE-BUILT: Display Metadata Panel (Native Streamlit) ---
                    with metadata_placeholder:
                        st.markdown("<div class='metadata-header'>Message Analysis</div>", unsafe_allow_html=True)
                        m_cols = st.columns(4)
                        # --- BUG FIX: Use the new labels ---
                        m_cols[0].metric(label="Word Count", value=metadata['word_count'])
                        m_cols[1].metric(label=caps_label, value=metadata['all_caps_count'])
                        m_cols[2].metric(label=links_label, value=metadata['links_count'])
                        m_cols[3].metric(label=special_label, value=metadata['special_chars_count'])
                        
                        if found_keywords:
                            st.divider()
                            st.markdown(f"**Flagged Keywords Found:** <span class='keywords'>{' , '.join(found_keywords)}</span>", unsafe_allow_html=True)
                            st.markdown("<div class='metadata-header' style='margin-top:15px; margin-bottom:8px;'>Annotated Text</div>", unsafe_allow_html=True)
                            st.markdown(f"<div class='annotated-text-box'>{highlighted_html_text}</div>", unsafe_allow_html=True)
                            
            except Exception as e:
                # --- UPDATED: Use native st.error ---
                result_placeholder.error(f"An error occurred during analysis: {e}")

# --- NEW: Gemini Link Scanner Button (Feature 1) ---
# This runs *outside* the analyze_button block to persist the button
if st.session_state.last_scanned_links and gemini_enabled:
    # --- BUG FIX: Add custom class to the button ---
    # We add the style here to ensure it's always available
    st.markdown('<style>.stButton>button.scan-links-btn { width: 100%; border-radius: 8px; font-weight: 600; padding: 10px 0; transition: all 0.3s ease; border: 2px solid #00CFFF; background-color: transparent; color: #00CFFF; margin-top: 1rem; } .stButton>button.scan-links-btn:hover { background-color: #00CFFF; color: #0d1117; box-shadow: 0 0 10px #00CFFF, 0 0 20px #00CFFF; }</style>', unsafe_allow_html=True)
    if st.button(f"🔎 Scan {len(st.session_state.last_scanned_links)} Link(s) for Threats", use_container_width=True, key="scan_links"):
        # --- BUG FIX: Call st.spinner() directly, not on the placeholder ---
        with st.spinner("Gemini is analyzing URLs..."):
            response = get_gemini_link_analysis(st.session_state.last_scanned_links)
            # --- BUG FIX: Save response to session state ---
            st.session_state.link_analysis_response = response
    
    # --- We add the class manually via JS as a fallback ---
    st.markdown(
        """
        <script>
        // Find all buttons, check text content
        const buttons = window.parent.document.querySelectorAll('button');
        buttons.forEach(btn => {
            if (btn.textContent.includes("Scan") && btn.textContent.includes("Link(s)")) {
                btn.classList.add('scan-links-btn');
            }
        });
        </script>
        """,
        unsafe_allow_html=True
    )


# --- NEW: Logic to *display* the saved link analysis ---
if st.session_state.link_analysis_response:
    # Use the placeholder to render the saved response
    with link_analysis_placeholder:
        st.markdown(f"""
        <div class="gemini-response-box">
            <div class.metadata-header">🔗 Gemini Link Analysis</div>
            {st.session_state.link_analysis_response}
        </div>
        """, unsafe_allow_html=True)


# --- Sample Buttons Section ---
with st.container(border=True):
    st.markdown("<h3 style='text-align: center; color: #a0a0a0; margin-top: 10px;'>Or Try a Sample:</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<h4 style='color: #66FF66; text-align: center;'>Ham Samples (Legitimate)</h4>", unsafe_allow_html=True)
        st.button("Load Ham 1 (Meeting)", on_click=load_sample, args=(HAM_SAMPLE_1,), use_container_width=True, type="secondary")
        st.button("Load Ham 2 (Game Night)", on_click=load_sample, args=(HAM_SAMPLE_2,), use_container_width=True, type="secondary")
        st.button("Load Ham 3 (Project Update)", on_click=load_sample, args=(HAM_SAMPLE_3,), use_container_width=True, type="secondary")

    with col2:
        st.markdown("<h4 style='color: #FF6666; text-align: center;'>Spam Samples (Suspicious)</h4>", unsafe_allow_html=True)
        st.button("Load Spam 1 (Cash Prize)", on_click=load_sample, args=(SPAM_SAMPLE_1,), use_container_width=True, type="secondary")
        st.button("Load Spam 2 (Security Alert)", on_click=load_sample, args=(SPAM_SAMPLE_2,), use_container_width=True, type="secondary")
        st.button("Load Spam 3 (Free iPhone)", on_click=load_sample, args=(SPAM_SAMPLE_3,), use_container_width=True, type="secondary")

# --- NEW: Session Dashboard (Feature 3) ---
with st.expander("📊 Session History & Stats"):
    history = st.session_state.analysis_history
    if not history:
        st.markdown("No messages analyzed yet in this session.")
    else:
        spam_count = sum(1 for item in history if item['type'] == 'spam')
        ham_count = len(history) - spam_count
        
        stat_cols = st.columns(3)
        stat_cols[0].metric("Total Scans", f"{len(history)}")
        stat_cols[1].metric("Spam Detected", f"{spam_count}")
        stat_cols[2].metric("Ham Detected", f"{ham_count}")
        
        # Create data for bar chart
        chart_data = pd.DataFrame([
           {"type": "Spam", "count": spam_count},
           {"type": "Ham", "count": ham_count}
        ])
        st.bar_chart(chart_data.set_index('type'))
        
        with st.expander("View Full Scan History"):
            for i, item in enumerate(reversed(history)): # Show newest first
                st.markdown(f"**Scan {len(history) - i}: {item['type'].upper()}** ({item['confidence']:.2f}%)")
                st.text_area("", value=item['text'], height=75, disabled=True, key=f"history_{i}")

# --- REMOVED JS HACK ---
# All button styling is now handled by the pure CSS block above.

# --- NEW: Sidebar Chatbot ---
st.sidebar.markdown("# 🤖 Cyber-Analyst Chat")
if not gemini_enabled:
    st.sidebar.error("Gemini AI features are disabled. Please check your API key.")
else:
    # Set a default model and system prompt for the chat
    chat_model = genai.GenerativeModel(
        model_name='gemini-2.5-flash-preview-09-2025',
        system_instruction="You are a helpful and concise Spam and Cybersecurity Analyst. Answer the user's questions about cybersecurity, spam, phishing, or message analysis. Keep your answers brief and easy to understand."
    )
    
    # Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat messages from history
    for message in st.session_state.chat_history:
        with st.sidebar.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.sidebar.chat_input("Ask about cybersecurity..."):
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        # Display user message
        with st.sidebar.chat_message("user"):
            st.markdown(prompt)

        # Generate and display AI response
        with st.sidebar.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # --- BUG FIX: Convert history to Gemini's expected format ---
                    gemini_history = []
                    for msg in st.session_state.chat_history[:-1]: # All but the last one
                        role = "model" if msg["role"] == "assistant" else msg["role"]
                        gemini_history.append({"role": role, "parts": [{"text": msg["content"]}]})
                    
                    chat = chat_model.start_chat(history=gemini_history)
                    response = chat.send_message(prompt)
                    response_text = response.text
                except Exception as e:
                    response_text = f"Sorry, I encountered an error: {e}"
                
                st.markdown(response_text)
        
        # Add assistant response to chat history
        st.session_state.chat_history.append({"role": "assistant", "content": response_text})


# --- Main Sidebar Info (Moved to bottom) ---
st.sidebar.markdown("---") # Divider
st.sidebar.markdown("# Model Details")
st.sidebar.info("""
This application uses a Multinomial Naive Bayes model, highly effective for text classification. 
It operates with high precision to minimize false positives (marking Ham as Spam).
""")

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
- **Algorithm:** Multinomial Naive Bayes
- **Vectorization:** TF-IDF
- **Features Used:** 3000
- **Reported Precision:** 1.0000
""")

# NEW: End of the main container
st.markdown('</div>', unsafe_allow_html=True)


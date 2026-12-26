from datetime import datetime
import json
import os
import re
import time
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# ==========================================
# ০. GOOGLE APPS SCRIPT WEB APP URL
# ==========================================
GOOGLE_SCRIPT_URL = "https://script.google.com/macros/s/AKfycbw0TfXSOJVWQvJMXIdaAfwZk9QxEjrUjJVUb3DnEd8IHJ4dtfqsJDsoONsVS1T4QK0B/exec"  # আপনার Apps Script Web App URL এখানে দিন

st.set_page_config(page_title="SmartLib PhD IR", page_icon="🧠", layout="wide")

defaults = {
    "stage": "consent",
    "participant_id": "",
    "group": "Group B (Experimental - Personalized IR)",
    "user_profile": {},
    "pretest_score": 0,
    "knowledge_level": "Beginner",
    "search_logs": [],
    "clicked_docs": [],
    "doc_open_times": {},
    "active_doc_id": None,
    "active_doc_start": None,
    "admin_authenticated": False,
    "local_phase2_override": False,
    "quiz_attempted": [],
    "user_notes": {},
}
for k, v in defaults.items():
  if k not in st.session_state:
    st.session_state[k] = v

# ==========================================
# ১. GOOGLE SHEET SYNC ও PHASE 2 LOCK
# ==========================================
def check_phase2_unlocked():
  if GOOGLE_SCRIPT_URL.strip():
    try:
      r = requests.get(GOOGLE_SCRIPT_URL.strip(), timeout=8)
      if r.status_code == 200:
        return bool(r.json().get("phase2_unlocked", False))
    except Exception:
      pass
  return st.session_state.local_phase2_override

def set_phase2_status(unlock_bool):
  st.session_state.local_phase2_override = unlock_bool
  if GOOGLE_SCRIPT_URL.strip():
    try:
      requests.post(
          GOOGLE_SCRIPT_URL.strip(),
          json={"action": "set_phase2_status", "unlocked": unlock_bool},
          timeout=10,
      )
    except Exception:
      pass

def save_record(record_dict, sheet_name, local_csv):
  df_new = pd.DataFrame([record_dict])
  df_new.to_csv(
      local_csv,
      mode="a" if os.path.exists(local_csv) else "w",
      header=not os.path.exists(local_csv),
      index=False,
      encoding="utf-8-sig",
  )
  if GOOGLE_SCRIPT_URL.strip():
    payload = {
        "sheet_name": sheet_name,
        "headers": list(record_dict.keys()),
        "row_data": [str(v) for v in record_dict.values()],
    }
    try:
      r = requests.post(GOOGLE_SCRIPT_URL.strip(), json=payload, timeout=15)
      if r.status_code == 200:
        return True, "Google Sheet-এ সংরক্ষিত হয়েছে!"
    except Exception as e:
      return False, f"Sync Error: {e}"
  return False, "শুধুমাত্র লোকাল CSV-তে সেভ হয়েছে (URL সেট করা নেই)।"

# ==========================================
# ২. CORPUS LOAD & BLOOM/JARGON ENRICHMENT
# ==========================================
@st.cache_data
def load_corpus():
  if not os.path.exists("documents.csv"):
    st.error("❌ 'documents.csv' ফাইলটি পাওয়া যায়নি!")
    st.stop()
  df = pd.read_csv("documents.csv").fillna("")

  def get_bloom(row):
    t = (str(row["title_en"]) + " " + str(row["abstract_en"])).lower()
    if (
        any(w in t for w in ["evaluate", "empirical", "framework", "optimize"])
        or row["complexity_level"] == "Hard"
    ):
      return "Evaluate & Create"
    elif (
        any(w in t for w in ["analyze", "impact", "experiment", "performance"])
        or row["complexity_level"] == "Moderate"
    ):
      return "Apply & Analyze"
    return "Remember & Understand"

  df["bloom_level"] = df.apply(get_bloom, axis=1)
  df["jargon_pct"] = df["abstract_en"].apply(
      lambda x: round(
          len([w for w in re.findall(r"\b[a-zA-Z]+\b", str(x)) if len(w) >= 10])
          / max(1, len(re.findall(r"\b[a-zA-Z]+\b", str(x))))
          * 100,
          1,
      )
  )
  return df

df_docs = load_corpus()

# ==========================================
# ৩. HYBRID BM25 + TF-IDF & COGNITIVE RE-RANKING
# ==========================================
def retrieve_documents(query, df, is_personalized, up):
  if not query.strip():
    return df.copy()
  corpus = (
      df["title_en"].astype(str)
      + " "
      + df["keywords"].astype(str)
      + " "
      + df["sub_topic"].astype(str)
      + " "
      + df["abstract_en"].astype(str)
  ).tolist()
  vec = TfidfVectorizer(stop_words="english")
  tfidf_mat = vec.fit_transform(corpus + [query])
  tfidf_s = cosine_similarity(tfidf_mat[-1], tfidf_mat[:-1]).flatten()

  tok = lambda t: re.findall(r"\b\w+\b", str(t).lower())
  bm25 = BM25Okapi([tok(d) for d in corpus])
  raw_b = np.array(bm25.get_scores(tok(query)))
  bm25_s = raw_b / raw_b.max() if raw_b.max() > 0 else raw_b

  res = df.copy()
  res["base_score"] = (0.5 * bm25_s) + (0.5 * tfidf_s)
  res = res[res["base_score"] > 0.01].copy()
  if res.empty:
    res = df.copy()
    res["base_score"] = 0.1

  if not is_personalized:
    res["final_score"] = res["base_score"]
    return res.sort_values(by="final_score", ascending=False)

  lvl_map = {"Beginner": "Easy", "Intermediate": "Moderate", "Advanced": "Hard"}
  target_c = lvl_map.get(up.get("knowledge_level", "Beginner"), "Easy")
  target_b = up.get("target_bloom", "Remember & Understand")
  sub_int = up.get("preferred_subtopic", "All")
  fam = up.get("perceived_familiarity", 3)

  boosts = []
  for _, r in res.iterrows():
    b = 0.30 if r["complexity_level"] == target_c else 0.0
    if r["bloom_level"] == target_b:
      b += 0.25
    if sub_int != "All" and sub_int.lower() in str(r["sub_topic"]).lower():
      b += 0.15
    if fam <= 2 and r["jargon_pct"] < 18.0:
      b += 0.10
    boosts.append(b)
  res["final_score"] = res["base_score"] + boosts
  return res.sort_values(by="final_score", ascending=False)

is_p2_open = check_phase2_unlocked()

# ==========================================
# ৪. SIDEBAR & ADMIN PANEL
# ==========================================
with st.sidebar:
  st.title("🧠 SmartLib PhD")
  st.success(
      "☁️ Google Sheet: Active"
      if GOOGLE_SCRIPT_URL.strip()
      else "⚠️ Google Sheet URL Not Set"
  )
  if st.session_state.participant_id:
    st.info(
        f"ID: **{st.session_state.participant_id}**\n\nGroup:"
        f" **{st.session_state.group}**"
    )

  with st.expander(
      "🔐 Researcher / Admin Panel",
      expanded=st.session_state.admin_authenticated,
  ):
    if not st.session_state.admin_authenticated:
      pwd = st.text_input("Admin Password", type="password")
      if st.button("🔓 Unlock Admin", use_container_width=True):
        if pwd.strip() == "phd2026":
          st.session_state.admin_authenticated = True
          st.rerun()
        else:
          st.error("ভুল পাসওয়ার্ড!")
    else:
      st.write(f"Corpus: **{len(df_docs)} docs**")
      if is_p2_open:
        st.info("Phase 2: **UNLOCKED**")
        if st.button("🔒 Lock Phase 2 for All", use_container_width=True):
          set_phase2_status(False)
          st.rerun()
      else:
        st.warning("Phase 2: **LOCKED**")
        if st.button(
            "🔓 Unlock Phase 2 for All",
            type="primary",
            use_container_width=True,
        ):
          set_phase2_status(True)
          st.rerun()
      if st.button("Exit Admin", use_container_width=True):
        st.session_state.admin_authenticated = False
        st.rerun()

# ==========================================
# ৫. MAIN TABS (PHASE 1 vs PHASE 2)
# ==========================================
t1, t2 = st.tabs([
    "🧪 Phase 1: Main Experiment",
    "🔓 Phase 2: Retention Test (Open)"
    if is_p2_open
    else "🔒 Phase 2: Retention Test (Locked)",
])

with t1:
  if st.session_state.stage == "consent":
    st.header("ধাপ ১: গবেষণা সম্মতিপত্র (Informed Consent)")
    c1, c2 = st.columns(2)
    pid = c1.text_input("Participant ID*", placeholder="P_001")
    grp = c2.selectbox(
        "Group*",
        [
            "Group B (Experimental - Personalized IR)",
            "Group A (Control - Traditional IR)",
        ],
    )
    agree = st.checkbox("আমি স্বেচ্ছায় গবেষণায় অংশগ্রহণ করতে সম্মত।")
    if st.button("শুরু করুন ➡️", type="primary"):
      if pid.strip() and agree:
        st.session_state.participant_id = pid.strip()
        st.session_state.group = grp
        st.session_state.stage = "pretest"
        st.rerun()
      else:
        st.error("ID দিন এবং সম্মতি চেকবক্সে টিক দিন।")

  elif st.session_state.stage == "pretest":
    st.header("ধাপ ২: কগনিটিভ ইউজার প্রোফাইলিং ও প্রি-টেস্ট")
    with st.form("pre_form"):
      c1, c2, c3 = st.columns(3)
      edu = c1.selectbox(
          "শিক্ষাগত যোগ্যতা", ["UG", "PG", "PhD Scholar", "Faculty"]
      )
      fam = c1.slider("AI in Education পূর্ব-পরিচিতি (1-5)", 1, 5, 3)
      bloom = c2.selectbox(
          "জ্ঞানীয় লক্ষ্য (Bloom's Level)",
          ["Remember & Understand", "Apply & Analyze", "Evaluate & Create"],
      )
      subt = c2.selectbox(
          "পছন্দের উপ-বিষয়",
          [
              "All",
              "Generative AI in Classroom",
              "Intelligent Tutoring Systems",
              "Automated Grading & Assessment",
          ],
      )
      style = c3.selectbox(
          "শেখার ধরন (Learning Style)",
          ["Verbal / Easy Summary", "Structured / Points", "Visual / Diagrams"],
      )
      lang = c3.selectbox(
          "ভাষা সহায়তা", ["English + Bengali", "English Only"]
      )

      st.divider()
      q1 = st.radio(
          "১. Intelligent Tutoring Systems (ITS)-এর প্রধান কাজ কী?",
          [
              "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগতভাবে শেখানো",
              "পরীক্ষার রুটিন তৈরি করা",
              "বিদ্যুৎ বিল হিসাব করা",
          ],
          index=None,
      )
      q2 = st.radio(
          "২. Bayesian Knowledge Tracing কোন কাজে ব্যবহৃত হয়?",
          [
              "শিক্ষার্থী কতটুকু শিখেছে তা অনুমান করতে",
              "বই বাঁধাই করতে",
              "ইন্টারনেট গতি বাড়াতে",
          ],
          index=None,
      )
      q3 = st.radio(
          "৩. Automated Essay Scoring কোন প্রযুক্তি ব্যবহার করে?",
          ["Natural Language Processing (NLP)", "Blockchain", "3D Printing"],
          index=None,
      )
      q4 = st.radio(
          "৪. Extraneous Cognitive Load কমানোর অর্থ কী?",
          [
              "অপ্রয়োজনীয় জটিলতা কমিয়ে তথ্য সহজ করা",
              "সিলেবাস দ্বিগুণ করা",
              "সময় কমিয়ে দেওয়া",
          ],
          index=None,
      )
      q5 = st.radio(
          "৫. জেনারেটিভ এআই-এর প্রধান সীমাবদ্ধতা কী?",
          [
              "Hallucination বা ভুল তথ্য তৈরি করা",
              "ইংরেজি পড়তে না পারা",
              "অফলাইনে কাজ করা",
          ],
          index=None,
      )

      if st.form_submit_button("সার্চ টাস্কে যান ➡️", type="primary"):
        if None in [q1, q2, q3, q4, q5]:
          st.error("সবগুলো প্রশ্নের উত্তর দিন।")
        else:
          sc = (
              sum([
                  q1 == "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগতভাবে শেখানো",
                  q2 == "শিক্ষার্থী কতটুকু শিখেছে তা অনুমান করতে",
                  q3 == "Natural Language Processing (NLP)",
                  q4 == "অপ্রয়োজনীয় জটিলতা কমিয়ে তথ্য সহজ করা",
                  q5 == "Hallucination বা ভুল তথ্য তৈরি করা",
              ])
          )
          kl = (
              "Beginner"
              if sc <= 2
              else ("Intermediate" if sc <= 4 else "Advanced")
          )
          st.session_state.pretest_score = sc
          st.session_state.knowledge_level = kl
          st.session_state.user_profile = {
              "edu_level": edu,
              "perceived_familiarity": fam,
              "target_bloom": bloom,
              "preferred_subtopic": subt,
              "learning_style": style,
              "lang_pref": lang,
              "knowledge_level": kl,
          }
          st.session_state.stage = "search"
          st.rerun()

  elif st.session_state.stage == "search":
    is_pers = "Group B" in st.session_state.group
    st.info(
        "🎯 **Research Task:** Find information about how Artificial"
        " Intelligence can improve student learning and academic performance."
        " Read relevant documents and prepare a summary."
    )

    c_h, c_d = st.columns([4, 1])
    c_h.subheader(
        f"🔍 {'Personalized IR (Group B)' if is_pers else 'Traditional IR (Group A)'}"
    )
    if c_d.button("✅ পড়া শেষ? Post-Test দিন", type="primary"):
      if (
          st.session_state.active_doc_id
          and st.session_state.active_doc_start
      ):
        el = round(time.time() - st.session_state.active_doc_start, 2)
        st.session_state.doc_open_times[st.session_state.active_doc_id] = round(
            st.session_state.doc_open_times.get(
                st.session_state.active_doc_id, 0
            )
            + el,
            2,
        )
      st.session_state.stage = "posttest"
      st.rerun()

    cs, cb = st.columns([5, 1])
    q_in = cs.text_input(
        "Search Query:", placeholder="AI student performance, ChatGPT tutoring..."
    )
    if cb.button("Search 🔎", use_container_width=True) and q_in.strip():
      st.session_state.search_logs.append(q_in.strip())

    res_df = retrieve_documents(
        q_in, df_docs, is_pers, st.session_state.user_profile
    )
    st.write(
        f"ফলাফল: **{len(res_df)}টি** | পঠিত:"
        f" **{len(set(st.session_state.clicked_docs))}টি**"
    )

    col_l, col_r = st.columns([1.1, 1.9])
    with col_l:
      for _, row in res_df.head(15).iterrows():
        with st.container(border=True):
          st.markdown(f"**{row['title_en']}**")
          st.caption(f"{row['authors_year']} | {row['sub_topic']}")
          if is_pers:
            st.caption(
                f"Complexity: `{row['complexity_level']}` | Bloom:"
                f" `{row['bloom_level']}`"
            )
          if st.button("📖 পড়ুন", key=f"r_{row['doc_id']}"):
            if (
                st.session_state.active_doc_id
                and st.session_state.active_doc_start
            ):
              el = round(time.time() - st.session_state.active_doc_start, 2)
              st.session_state.doc_open_times[
                  st.session_state.active_doc_id
              ] = round(
                  st.session_state.doc_open_times.get(
                      st.session_state.active_doc_id, 0
                  )
                  + el,
                  2,
              )
            st.session_state.active_doc_id = row["doc_id"]
            st.session_state.active_doc_start = time.time()
            st.session_state.clicked_docs.append(row["doc_id"])
            st.rerun()

    with col_r:
      if st.session_state.active_doc_id:
        doc = df_docs[df_docs["doc_id"] == st.session_state.active_doc_id].iloc[
            0
        ]
        with st.container(border=True):
          st.subheader(doc["title_en"])
          if not is_pers:
            st.write(doc["abstract_en"])
          else:
            if "Bengali" in st.session_state.user_profile.get("lang_pref", ""):
              st.markdown(f"**বাংলা শিরোনাম:** {doc['title_bn']}")
            tabs = st.tabs([
                "💡 Easy Summary",
                "🇧🇩 বাংলা সারসংক্ষেপ",
                "🔬 Method & Findings",
                "🖼️ Visual",
                "📝 Self-Check Quiz",
                "🗒️ Scratchpad Notes",
                "📄 Abstract",
            ])
            with tabs[0]:
              st.success(str(doc["easy_explanation_en"]))
              st.text(str(doc["key_points"]))
            with tabs[1]:
              st.info(str(doc["bengali_summary"]))
            with tabs[2]:
              st.write("**Methodology:** " + str(doc["methodology_brief"]))
              st.write("**Key Findings:** " + str(doc["key_findings"]))
            with tabs[3]:
              if doc["image_url"]:
                st.image(
                    str(doc["image_url"]),
                    caption=str(doc["image_caption"]),
                    width=350,
                )
            with tabs[4]:
              st.markdown("**Quick Assimilation Self-Check:**")
              try:
                qa_list = json.loads(str(doc["comprehension_qa"]))
                for i, qa in enumerate(qa_list):
                  ans = st.radio(
                      qa["question"],
                      qa["options"],
                      index=None,
                      key=f"qa_{doc['doc_id']}_{i}",
                  )
                  if ans:
                    if doc["doc_id"] not in st.session_state.quiz_attempted:
                      st.session_state.quiz_attempted.append(doc["doc_id"])
                    if ans == qa["answer"]:
                      st.success("✅ সঠিক উত্তর!")
                    else:
                      st.error(f"❌ ভুল উত্তর। সঠিক উত্তর: {qa['answer']}")
              except Exception:
                st.write("এই ডকুমেন্টের জন্য কোনো কুইজ নেই।")
            with tabs[5]:
              st.caption(
                  "এখানে মূল পয়েন্ট নোট করুন (Post-Test লেখার সময় দেখতে পাবেন):"
              )
              curr_note = st.session_state.user_notes.get(doc["doc_id"], "")
              new_note = st.text_area(
                  "আপনার নোট:",
                  value=curr_note,
                  height=120,
                  key=f"note_{doc['doc_id']}",
              )
              if st.button("💾 নোট সেভ করুন", key=f"snote_{doc['doc_id']}"):
                st.session_state.user_notes[doc["doc_id"]] = new_note
                st.success("নোট সংরক্ষিত হয়েছে!")
            with tabs[6]:
              st.write(str(doc["abstract_en"]))
      else:
        st.info("👈 বাম পাশ থেকে যেকোনো ডকুমেন্ট নির্বাচন করুন।")

  elif st.session_state.stage == "posttest":
    st.header("ধাপ ৪: পোস্ট-টেস্ট ও তথ্য আত্তীকরণ মূল্যায়ন")
    all_notes = "\n".join(
        [v for v in st.session_state.user_notes.values() if v.strip()]
    )
    if all_notes:
      with st.expander("🗒️ আপনার সংরক্ষিত Scratchpad নোটগুলো দেখুন"):
        st.text(all_notes)

    with st.form("post_form"):
      u1 = st.radio(
          "১. এআই টিউটরিং সিস্টেম কীভাবে সাহায্য করে?",
          [
              "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগত সহায়তা দিয়ে",
              "সবাইকে কঠিন বই দিয়ে",
              "শিক্ষক চাকরিচ্যুত করে",
          ],
          index=None,
      )
      u2 = st.radio(
          "২. Automated Essay Grading-এর প্রধান সুবিধা কী?",
          [
              "তাৎক্ষণিক গঠনমূলক ফিডব্যাক",
              "পরীক্ষা ছাড়া পাস",
              "হাতে লেখার গতি বৃদ্ধি",
          ],
          index=None,
      )
      u3 = st.radio(
          "৩. এআই ব্যবহারে Cognitive Load-এর কী পরিবর্তন হয়?",
          [
              "অপ্রয়োজনীয় মানসিক চাপ কমে ও মনে থাকে",
              "চাপ বেড়ে যায়",
              "পরিবর্তন হয় না",
          ],
          index=None,
      )
      syn = st.text_area(
          "৪. নিজের ভাষায় সারসংক্ষেপ লিখুন: AI কীভাবে শিক্ষার্থীদের শেখার মান"
          " উন্নত করে?*",
          height=120,
      )
      paas = st.slider(
          "৫. Paas Mental Effort Scale (1 = খুব কম পরিশ্রম, 9 = অত্যধিক"
          " মানসিক চাপ)*",
          1,
          9,
          5,
      )
      sat = st.slider("৬. সিস্টেম সন্তুষ্টি (1-5)", 1, 5, 4)

      if st.form_submit_button("ফলাফল জমা দিন ✅", type="primary"):
        if None in [u1, u2, u3] or len(syn.strip()) < 20:
          st.error("সবগুলো প্রশ্নের উত্তর দিন এবং সারসংক্ষেপ লিখুন।")
        else:
          u_sc = sum([
              u1 == "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগত সহায়তা দিয়ে",
              u2 == "তাৎক্ষণিক গঠনমূলক ফিডব্যাক",
              u3 == "অপ্রয়োজনীয় মানসিক চাপ কমে ও মনে থাকে",
          ])
          rec = {
              "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              "participant_id": st.session_state.participant_id,
              "group": st.session_state.group,
              "edu_level": st.session_state.user_profile.get("edu_level"),
              "familiarity": st.session_state.user_profile.get(
                  "perceived_familiarity"
              ),
              "bloom_target": st.session_state.user_profile.get("target_bloom"),
              "learning_style": st.session_state.user_profile.get(
                  "learning_style"
              ),
              "pretest_score": st.session_state.pretest_score,
              "knowledge_level": st.session_state.knowledge_level,
              "query_count": len(st.session_state.search_logs),
              "unique_docs_read": len(set(st.session_state.clicked_docs)),
              "total_read_sec": round(
                  sum(st.session_state.doc_open_times.values()), 2
              ),
              "self_checks_attempted": len(set(st.session_state.quiz_attempted)),
              "notes_word_count": len(all_notes.split()),
              "understanding_score": u_sc,
              "synthesis_words": len(syn.split()),
              "synthesis_text": syn.strip(),
              "paas_mental_effort": paas,
              "satisfaction": sat,
          }
          ok, msg = save_record(rec, "Main_Experiment", "experiment_logs.csv")
          st.session_state.last_rec = rec
          st.session_state.save_msg = msg
          st.session_state.stage = "complete"
          st.rerun()

  elif st.session_state.stage == "complete":
    st.balloons()
    st.success(f"🎉 সম্পন্ন হয়েছে! ({st.session_state.save_msg})")
    if st.button("🔄 পরবর্তী অংশগ্রহণকারীর জন্য রিসেট করুন"):
      for k in defaults:
        if k not in {"admin_authenticated", "local_phase2_override"}:
          st.session_state[k] = defaults[k]
      st.rerun()

with t2:
  if not is_p2_open:
    st.warning("🔒 Phase 2 (24-Hour Retention Test) বর্তমানে লক করা আছে।")
    if st.button("🔄 রিফ্রেশ করুন"):
      st.rerun()
  else:
    st.header("⏳ ২৪ ঘণ্টা পরের Retention Test")
    with st.form("ret_form"):
      r_pid = st.text_input(
          "Participant ID*", value=st.session_state.participant_id
      )
      r_grp = st.selectbox(
          "Group*",
          [
              "Group B (Experimental - Personalized IR)",
              "Group A (Control - Traditional IR)",
          ],
      )
      rq1 = st.radio(
          "১. ITS কীভাবে পড়াশোনার কঠিনতা নিয়ন্ত্রণ করে?",
          [
              "জ্ঞানের স্তর ট্র্যাক করে সহজ বা কঠিন কনটেন্ট দেখায়",
              "শুধু ভিডিও দেখায়",
              "নম্বর কমিয়ে দেয়",
          ],
          index=None,
      )
      rq2 = st.radio(
          "২. Generative AI কীভাবে ফলাফল উন্নত করে?",
          [
              "সহজ ভাষায় ব্যাখ্যা করে ব্যক্তিগত টিউটরের মতো কাজ করে",
              "থিসিস লিখে জমা দেয়",
              "উপস্থিতি বাড়ায়",
          ],
          index=None,
      )
      rq3 = st.radio(
          "৩. Automated Grading-এর সুবিধা কী?",
          [
              "তাৎক্ষণিক ফিডব্যাক পাওয়া",
              "রোবট দিয়ে ক্লাস নেওয়া",
              "বই কমানো",
          ],
          index=None,
      )
      rq4 = st.radio(
          "৪. সহজ সারসংক্ষেপ ও ভিজ্যুয়াল যুক্ত করলে কী হয়?",
          [
              "Extraneous Cognitive Load কমে ও তথ্য দীর্ঘস্থায়ী মনে থাকে",
              "ক্লান্তি বাড়ে",
              "মনে থাকে না",
          ],
          index=None,
      )
      r_txt = st.text_area("৫. মুক্ত স্মৃতিচারণ (মনে থাকা ২-৩টি তথ্য লিখুন)*")
      if st.form_submit_button("জমা দিন ✅", type="primary"):
        if (
            not r_pid.strip()
            or None in [rq1, rq2, rq3, rq4]
            or len(r_txt.strip()) < 15
        ):
          st.error("সব তথ্য পূরণ করুন।")
        else:
          rsc = sum([
              rq1 == "জ্ঞানের স্তর ট্র্যাক করে সহজ বা কঠিন কনটেন্ট দেখায়",
              rq2 == "সহজ ভাষায় ব্যাখ্যা করে ব্যক্তিগত টিউটরের মতো কাজ করে",
              rq3 == "তাৎক্ষণিক ফিডব্যাক পাওয়া",
              rq4 == "Extraneous Cognitive Load কমে ও তথ্য দীর্ঘস্থায়ী মনে থাকে",
          ])
          r_rec = {
              "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              "participant_id": r_pid.strip(),
              "group": r_grp,
              "retention_score": rsc,
              "recall_words": len(r_txt.split()),
              "recall_text": r_txt.strip(),
          }
          ok, msg = save_record(r_rec, "Retention_Test", "retention_logs.csv")
          st.success(f"🎉 ধন্যবাদ! আপনার স্কোর: {rsc}/4 ({msg})")

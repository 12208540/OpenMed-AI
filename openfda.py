import os
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

# Get the directory of the current file to resolve paths relatively
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

# Use ChromaDB's built-in ONNX-based embedding function.
# No extra pip install needed (chromadb ships with it via onnxruntime).
embedding_func = DefaultEmbeddingFunction()

# Initialize ChromaDB persistent client
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

COLLECTION_NAME = "mimic_clinical_reasoning"

def get_or_create_collection():
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_func
    )

def seed_database():
    """Seeds the local RAG database with synthetic MIMIC-IV style clinical reasoning chains."""
    try:
        collection = get_or_create_collection()

        # If the database already has items, we don't need to re-seed
        if collection.count() > 0:
            print(f"✅ Local RAG Database already seeded with {collection.count()} clinical guidelines.")
            return

        print("🌱 Seeding Local RAG Database with MIMIC-style clinical reasoning...")

        # Synthetic clinical scenarios mimicking ICU/hospital reasoning pipelines
        documents = [
            "SYMPTOMS: shortness of breath, pedal edema, elevated BNP. | REASONING: Evaluate for Congestive Heart Failure (CHF). | LABS: Echocardiogram, Renal function (creatinine, BUN) to assess cardiorenal status. | MEDS: Furosemide (loop diuretic), ACE inhibitor. | RED FLAGS: Acute respiratory distress requires immediate escalation.",
            "PRESCRIPTION: Metformin 500mg. | REASONING: First-line Type 2 Diabetes management. | MECHANISM: Decreases hepatic glucose production and increases insulin sensitivity. | LABS: HbA1c every 3-6 months, baseline creatinine. | WARNINGS: Monitor for GI upset; rare but life-threatening risk of lactic acidosis, especially with poor renal function or concurrent iodinated contrast.",
            "REPORT: Hemoglobin 9.5 g/dL (LOW), MCV 72 fL (LOW). | REASONING: Microcytic anemia, highly suspicious for iron deficiency. | LABS: Ferritin, TIBC (Total Iron Binding Capacity), Iron saturation. | PLAN: Recommend iron supplementation. Essential to investigate underlying source of potential blood loss (e.g., GI bleed, heavy menstruation).",
            "PRESCRIPTION: Lisinopril 10mg. | REASONING: Hypertension or heart failure management (ACE inhibitor). | MECHANISM: Prevents conversion of angiotensin I to angiotensin II, leading to vasodilation. | LABS: Potassium (risk of hyperkalemia), Creatinine. | WARNINGS: Common side effect is a dry hacking cough. Teratogenic (contraindicated in pregnancy).",
            "REPORT: Elevated Troponin I, ST-segment elevation on ECG. | REASONING: Acute Myocardial Infarction (STEMI). | LABS: Serial troponins, lipid panel. | PLAN: True medical emergency. Requires immediate reperfusion therapy (PCI or thrombolytics), dual antiplatelet therapy, anticoagulation.",
            "PRESCRIPTION: Amoxicillin/Clavulanate (Augmentin). | REASONING: Treatment for bacterial infections (e.g., acute otitis media, sinusitis, animal bites). | MECHANISM: Beta-lactam antibiotic with a beta-lactamase inhibitor to overcome bacterial resistance. | WARNINGS: Potential for hepatotoxicity later; high rate of GI upset/diarrhea. Advise taking with food.",
            "SYMPTOMS: Polyuria, polydipsia, weight loss, sweet-smelling breath. | REASONING: Diabetic Ketoacidosis (DKA), commonly Type 1 Diabetes presentation. | LABS: Blood glucose, urine or serum ketones, ABG (arterial blood gas) to check pH, basic metabolic panel (anion gap). | PLAN: Medical emergency requiring IV insulin, aggressive fluid resuscitation, and careful potassium replacement.",
            "REPORT: High TSH (Thyroid Stimulating Hormone), Low Free T4. | REASONING: Primary Hypothyroidism. | LABS: Thyroid antibodies (TPO) to rule out Hashimoto's. | PLAN: Initiate Levothyroxine therapy. Recheck TSH in 6 weeks as half-life is long.",
            "PRESCRIPTION: Atorvastatin 40mg. | REASONING: Hyperlipidemia / prevention of cardiovascular disease. | MECHANISM: HMG-CoA reductase inhibitor, reducing hepatic cholesterol synthesis. | LABS: Fasting lipid panel, LFTs (liver function tests), CK (creatine kinase) if muscle pain occurs. | WARNINGS: Risk of myopathy/rhabdomyolysis.",
            "REPORT: Chest X-ray showing hyperinflation, flattened diaphragm. | REASONING: Chronic Obstructive Pulmonary Disease (COPD) or severe asthma. | LABS: Spirometry (PFTs), Alpha-1 antitrypsin (if young). | PLAN: Smoking cessation is paramount. Evaluate need for bronchodilators or inhaled corticosteroids.",
            "PRESCRIPTION: Warfarin (Coumadin). | REASONING: Anticoagulation for atrial fibrillation, DVT, or PE. | MECHANISM: Vitamin K antagonist. | LABS: Strict INR monitoring required (target usually 2.0-3.0). | WARNINGS: Extremely high risk of severe bleeding. Dozens of drug interactions (e.g., antibiotics, NSAIDs). Dietary Vitamin K must remain perfectly consistent.",
            "PRESCRIPTION: Levothyroxine (Synthroid). | REASONING: Hypothyroidism. | MECHANISM: Synthetic T4 hormone replacement. | LABS: TSH every 6-8 weeks until stable. | WARNINGS: MUST be taken on an empty stomach with only water, 30-60 minutes before breakfast. Interacts heavily with calcium, iron, and antacids.",
            "PRESCRIPTION: Omeprazole (Prilosec) or Pantoprazole. | REASONING: GERD, peptic ulcer disease. | MECHANISM: Proton pump inhibitor (PPI). | LABS: Long-term use requires monitoring Magnesium and B12. | WARNINGS: Increased risk of C. diff infection and bone fractures with long-term use.",
            "PRESCRIPTION: Sertraline (Zoloft) or Escitalopram (Lexapro). | REASONING: Major Depressive Disorder, Generalized Anxiety Disorder. | MECHANISM: SSRI. | WARNINGS: Black box warning for increased suicidal ideation in young adults during first weeks of use. Risk of Serotonin Syndrome if combined with MAOIs or triptans. Do not stop abruptly (withdrawal).",
            "PRESCRIPTION: Amlodipine (Norvasc). | REASONING: Hypertension, angina. | MECHANISM: Calcium channel blocker. | WARNINGS: Classic, highly common side effect is peripheral/pedal edema (swollen ankles). May cause reflex tachycardia.",
            "PRESCRIPTION: Ibuprofen, Naproxen, Celecoxib. | REASONING: Pain, inflammation (NSAIDs). | MECHANISM: COX-1/COX-2 inhibition. | LABS: Renal function, blood pressure. | WARNINGS: Can cause acute kidney injury, increases blood pressure, GI bleeding risk. Exacerbates heart failure. STRICTLY avoid in late pregnancy.",
            "PRESCRIPTION: Furosemide (Lasix). | REASONING: Edema associated with congestive heart failure, liver cirrhosis, or renal disease. | MECHANISM: Loop diuretic. | LABS: Strict monitoring of Potassium (causes hypokalemia), Sodium, BUN, and Creatinine. | WARNINGS: Can cause profound diuresis and electrolyte depletion.",
            "PRESCRIPTION: Levofloxacin or Ciprofloxacin. | REASONING: Severe bacterial infections (Fluoroquinolones). | MECHANISM: DNA gyrase inhibitor. | WARNINGS: Black box warning for Achilles tendon rupture, peripheral neuropathy, and CNS effects. Prolongs QT interval on ECG. Avoid in myasthenia gravis.",
            "PRESCRIPTION: Methotrexate. | REASONING: Rheumatoid arthritis, psoriasis, certain cancers. | MECHANISM: Folate antimetabolite (immunosuppressant). | LABS: CBC, LFTs, Renal function testing perfectly routinely. | WARNINGS: Highly teratogenic. Causes bone marrow suppression and hepatotoxicity. Must prescribe daily folic acid along with it.",
            "PRESCRIPTION: Albuterol (Salbutamol) Inhaler or Levolin. | REASONING: Acute asthma exacerbation or bronchospasm. | MECHANISM: Short-acting beta-2 agonist (SABA). | WARNINGS: Can cause tachycardia, tremors, and anxiety. If used more than twice a week for asthma, baseline controller therapy must be increased. In children, monitor for hyperactivity.",
            "PRESCRIPTION: Calpol or Paracetamol (250/5 or 120/5). | REASONING: Fever and mild to moderate pain management in pediatrics. | MECHANISM: Analgesic and antipyretic; inhibits prostaglandin synthesis in the CNS. | DOSING: 15mg/kg per dose, every 4-6 hours. | WARNINGS: Strict adherence to weight-based dosing to avoid hepatotoxicity (liver damage).",
            "PRESCRIPTION: Meftal-P (Mefenamic Acid 100/5). | REASONING: Highly effective for persistent high fever (antipyretic) and pain in children. | MECHANISM: NSAID; inhibits COX-1 and COX-2. | WARNINGS: Use with caution in children with asthma (risk of bronchospasm). Can cause GI upset; ideally give with food. Use only when Paracetamol is insufficient.",
            "PRESCRIPTION: Delcon (Chlorpheniramine/Phenylephrine). | REASONING: Symptomatic relief of common cold, allergic rhinitis, or nasal congestion. | MECHANISM: Antihistamine and decongestant. | WARNINGS: Can cause sedation/drowsiness in children or paradoxical excitation. Monitor for increased heart rate."
        ]

        ids = [f"doc_{i}" for i in range(len(documents))]
        metadatas = [{"type": "clinical_reasoning", "source": "synthetic_mimic"} for _ in documents]

        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"✅ Successfully seeded {collection.count()} clinical documents into Local RAG.")

    except Exception as e:
        print(f"⚠️  RAG database seeding failed (non-fatal): {e}")
        print("   The app will continue working without RAG context.")


def query_clinical_guidelines(query: str, n_results: int = 2) -> str:
    """Queries the local RAG database for relevant medical reasoning instructions."""
    try:
        collection = get_or_create_collection()
        if collection.count() == 0:
            return ""

        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count())
        )

        docs = results.get("documents", [[]])[0]

        if not docs:
            return ""

        rag_context = "--- BACKGROUND MEDICAL KNOWLEDGE (NOT PATIENT DATA) ---\n"
        for idx, doc in enumerate(docs):
            rag_context += f"REFERENCE {idx+1}: {doc}\n"

        return rag_context

    except Exception as e:
        print(f"⚠️  RAG query failed (non-fatal): {e}")
        return ""


if __name__ == "__main__":
    seed_database()
    print("\nTest Query 'high blood pressure meds':")
    print(query_clinical_guidelines("high blood pressure meds"))

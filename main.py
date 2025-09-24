import gradio as gr 
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockEmbeddings, ChatBedrock

load_dotenv()

access_key = os.getenv("AWS_ACCESS_KEY_ID")
secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
session_token = os.getenv("AWS_SESSION_TOKEN")
# ========== LangChain Setup ==========

def process_resume(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

def analyze_with_jd(vectorstore, job_desc):
    docs = vectorstore.similarity_search(job_desc, k=5)
    resume_text = " ".join([d.page_content for d in docs])
    return resume_text

# LLM


llm = ChatBedrock(
    model="anthropic.claude-3-5-sonnet-20240620-v1:0",
    temperature=0.2
)

def jd_analyzer(resume_text, job_desc):
    prompt = f"""
    You are a Career Analyzer.
    Compare this resume with the job description.
    Resume: {resume_text}
    Job Description: {job_desc}

    1. List matching skills.
    2. List missing skills.
    3. Suggest improvements.
    """
    return llm.invoke(prompt)

def resume_writer(resume_text, job_desc):
    prompt = f"""
    You are a Resume Expert. Analyze the resume and job description, then provide specific improvements organized by section.

    Structure your response with clear sections:
    
    SKILLS:
    - List specific technical skills to add
    - Programming languages, frameworks, tools mentioned in job description
    
    EXPERIENCE:
    - Suggest specific achievements or projects to highlight
    - Quantifiable results and metrics to add
    - Action verbs and keywords from job description
    
    EDUCATION:
    - Relevant courses, certifications, or training to add
    - Online courses or bootcamps that match job requirements
    
    SUMMARY/OBJECTIVE:
    - How to improve the professional summary
    - Key phrases to include from job description
    
    Resume: {resume_text}
    Job Description: {job_desc}
    
    Provide actionable, specific suggestions for each section.
    """
    return llm.invoke(prompt)

def career_coach(missing_skills_text):
    prompt = f"""
    You are a Career Coach. Create a detailed 3-month learning plan based on the missing skills analysis.

    Structure your response with specific courses and what skills they improve:

    MONTH 1 - FOUNDATION:
    Course: [Course Name]
    Platform: [Coursera/Udemy/Free/YouTube]
    Duration: [X weeks]
    Cost: [Free/Paid amount]
    Skills You'll Gain: [List specific skills]
    Why Important: [How it helps for the job]

    MONTH 2 - INTERMEDIATE:
    Course: [Course Name]
    Platform: [Platform name]
    Duration: [X weeks] 
    Cost: [Free/Paid amount]
    Skills You'll Gain: [List specific skills]
    Why Important: [How it helps for the job]

    MONTH 3 - ADVANCED:
    Course: [Course Name]
    Platform: [Platform name]
    Duration: [X weeks]
    Cost: [Free/Paid amount]
    Skills You'll Gain: [List specific skills]
    Why Important: [How it helps for the job]

    ADDITIONAL RESOURCES:
    - Free YouTube channels
    - Practice projects
    - Communities to join
    - Certification paths

    PRACTICAL PROJECTS:
    - Project 1: [What to build and why]
    - Project 2: [What to build and why]
    - Project 3: [What to build and why]

    Based on missing skills: {missing_skills_text}
    
    Provide specific course names, platforms, and clear skill outcomes for each recommendation.
    """
    return llm.invoke(prompt)

# ========== Main Function ==========

def analyze_resume(resume_pdf, job_desc):
    # Defensive: ensure all text variables are strings
    def safe_str(val):
        return str(val) if val is not None else ""
    job_desc_str = str(job_desc) if job_desc is not None else ""
    if resume_pdf is None or not job_desc_str.strip():
        return "❌ Please upload a resume and paste a job description.", "", ""

    try:
        # Step 1: Process Resume
        vectorstore = process_resume(resume_pdf)

        # Step 2: Extract relevant resume chunks
        resume_text = safe_str(analyze_with_jd(vectorstore, job_desc))

        # Step 3: Agents
        analysis_msg = jd_analyzer(resume_text, job_desc)
        improved_resume_msg = resume_writer(resume_text, job_desc)
        learning_plan_msg = career_coach(analysis_msg)

        # Extract text from AIMessage if needed
        def get_content(msg):
            if hasattr(msg, 'content'):
                return msg.content
            return str(msg)

        analysis = safe_str(get_content(analysis_msg))
        improved_resume = safe_str(get_content(improved_resume_msg))
        learning_plan = safe_str(get_content(learning_plan_msg))

        # --- Parse analysis for sections ---
        import re
        def extract_section(text, section):
            # Try multiple patterns to match different LLM output formats
            patterns = [
                rf"(?:^|\n)\s*\d+\.\s*{section}:?\s*(.*?)(?=\n\s*\d+\.|$)",
                rf"(?:^|\n)\s*{section}:?\s*(.*?)(?=\n\s*\d+\.|$)",
                rf"{section}:?\s*(.*?)(?=\n|$)"
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                if match and match.group(1) and match.group(1).strip():
                    return match.group(1).strip()
            return ""

        matching_skills = extract_section(analysis, "(?:Matching Skills|matching skills)")
        missing_skills = extract_section(analysis, "(?:Missing Skills|missing skills)")
        suggestions = extract_section(analysis, "(?:Suggestions for Improvement|Suggest improvements|suggestions)")

        # Format analysis output
        analysis_output = f"""
<b>Matching Skills:</b><br>{matching_skills.replace(chr(10), '<br>')}<br><br>
<b>Missing Skills:</b><br>{missing_skills.replace(chr(10), '<br>')}<br><br>
<b>Suggestions:</b><br>{suggestions.replace(chr(10), '<br>')}"""

        # Format improved resume with structured headings
        def format_resume_improvements(text):
            import re
            if not text:
                return "No improvements suggested."
            
            # Define resume sections with keywords to look for
            sections = {
                "Skills": ["skill", "technology", "programming", "software", "tool", "framework", "language"],
                "Experience": ["experience", "project", "work", "job", "role", "position", "achievement"],
                "Education": ["education", "course", "certification", "degree", "training", "learning"],
                "Summary/Objective": ["summary", "objective", "profile", "introduction", "about"],
                "Additional Improvements": []  # catch-all for other suggestions
            }
            
            # Split the text into lines and categorize
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            categorized = {section: [] for section in sections}
            
            for line in lines:
                line_lower = line.lower()
                categorized_flag = False
                
                # Try to categorize each line based on keywords
                for section, keywords in sections.items():
                    if section == "Additional Improvements":
                        continue
                    
                    if any(keyword in line_lower for keyword in keywords):
                        # Clean up the line (remove bullets, numbers, etc.)
                        clean_line = re.sub(r'^[\-\*\d\.\)]+\s*', '', line).strip()
                        if clean_line:
                            categorized[section].append(clean_line)
                            categorized_flag = True
                            break
                
                # If not categorized, add to Additional Improvements
                if not categorized_flag:
                    clean_line = re.sub(r'^[\-\*\d\.\)]+\s*', '', line).strip()
                    if clean_line and len(clean_line) > 10:  # Only meaningful suggestions
                        categorized["Additional Improvements"].append(clean_line)
            
            # Build formatted HTML output
            formatted_output = "<div style='font-family: Arial, sans-serif;'>"
            
            for section, items in categorized.items():
                if items:  # Only show sections that have content
                    formatted_output += f"""
                    <div style='margin-bottom: 25px;'>
                        <h3 style='color: #2563eb; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; margin-bottom: 15px;'>
                            📋 {section}
                        </h3>
                        <ul style='list-style-type: none; padding-left: 0;'>
                    """
                    
                    for item in items:
                        formatted_output += f"""
                        <li style='background: #f3f4f6; margin: 8px 0; padding: 12px; border-left: 4px solid #3b82f6; border-radius: 4px;'>
                            ✅ {item}
                        </li>
                        """
                    
                    formatted_output += "</ul></div>"
            
            formatted_output += "</div>"
            return formatted_output if any(categorized.values()) else improved_resume

        resume_bullets = format_resume_improvements(improved_resume)

        # Format learning plan with structured course information
        def format_learning_plan(text):
            import re
            if not text:
                return "No learning plan generated."
            
            # Define sections to look for
            month_sections = ["MONTH 1", "MONTH 2", "MONTH 3"]
            other_sections = ["ADDITIONAL RESOURCES", "PRACTICAL PROJECTS", "CERTIFICATION"]
            
            formatted_output = "<div style='font-family: Arial, sans-serif;'>"
            
            # Process month-by-month sections
            for month in month_sections:
                # Extract content for this month
                pattern = rf"{month}[^\n]*:(.*?)(?=MONTH \d+|ADDITIONAL|PRACTICAL|CERTIFICATION|$)"
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                
                if match:
                    month_content = match.group(1).strip()
                    if month_content:
                        # Parse course information
                        course_info = parse_course_info(month_content)
                        
                        formatted_output += f"""
                        <div style='margin-bottom: 30px; border: 2px solid #3b82f6; border-radius: 10px; padding: 20px; background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);'>
                            <h3 style='color: #1e40af; margin-bottom: 15px; font-size: 18px;'>
                                📅 {month.title().replace('_', ' ')} - {course_info.get('phase', 'Foundation')}
                            </h3>
                            
                            <div style='background: white; padding: 15px; border-radius: 8px; margin-bottom: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                                <h4 style='color: #059669; margin: 0 0 10px 0;'>🎓 {course_info.get('course', 'Course Information')}</h4>
                                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px;'>
                                    <div><strong>Platform:</strong> {course_info.get('platform', 'TBD')}</div>
                                    <div><strong>Duration:</strong> {course_info.get('duration', 'TBD')}</div>
                                    <div><strong>Cost:</strong> {course_info.get('cost', 'TBD')}</div>
                                </div>
                                
                                <div style='margin: 10px 0;'>
                                    <strong style='color: #7c3aed;'>🎯 Skills You'll Gain:</strong>
                                    <div style='background: #f3f4f6; padding: 8px; border-radius: 4px; margin-top: 5px;'>
                                        {course_info.get('skills', 'Skills information will be provided')}
                                    </div>
                                </div>
                                
                                <div style='margin: 10px 0;'>
                                    <strong style='color: #dc2626;'>💡 Why Important:</strong>
                                    <div style='background: #fef2f2; padding: 8px; border-radius: 4px; margin-top: 5px; border-left: 4px solid #dc2626;'>
                                        {course_info.get('importance', 'This will help you advance in your career')}
                                    </div>
                                </div>
                            </div>
                        </div>
                        """
            
            # Process other sections
            for section in other_sections:
                pattern = rf"{section}[^\n]*:(.*?)(?=MONTH \d+|ADDITIONAL|PRACTICAL|CERTIFICATION|$)"
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                
                if match:
                    section_content = match.group(1).strip()
                    if section_content:
                        formatted_output += f"""
                        <div style='margin-bottom: 25px; background: #f9fafb; padding: 20px; border-radius: 8px; border-left: 5px solid #6366f1;'>
                            <h3 style='color: #4338ca; margin-bottom: 15px;'>
                                {'📚' if 'RESOURCES' in section else '🛠️' if 'PROJECTS' in section else '🏆'} {section.title().replace('_', ' ')}
                            </h3>
                            <div style='line-height: 1.6;'>
                                {format_section_content(section_content)}
                            </div>
                        </div>
                        """
            
            formatted_output += "</div>"
            return formatted_output if formatted_output != "<div style='font-family: Arial, sans-serif;'></div>" else learning_plan

        def parse_course_info(content):
            """Parse course information from text"""
            info = {}
            
            # Extract course name
            course_match = re.search(r'Course:\s*([^\n]+)', content, re.IGNORECASE)
            info['course'] = course_match.group(1).strip() if course_match else "Course Details"
            
            # Extract platform
            platform_match = re.search(r'Platform:\s*([^\n]+)', content, re.IGNORECASE)
            info['platform'] = platform_match.group(1).strip() if platform_match else "Online Platform"
            
            # Extract duration
            duration_match = re.search(r'Duration:\s*([^\n]+)', content, re.IGNORECASE)
            info['duration'] = duration_match.group(1).strip() if duration_match else "Self-paced"
            
            # Extract cost
            cost_match = re.search(r'Cost:\s*([^\n]+)', content, re.IGNORECASE)
            info['cost'] = cost_match.group(1).strip() if cost_match else "Check platform"
            
            # Extract skills
            skills_match = re.search(r'Skills You\'ll Gain:\s*([^\n]+(?:\n[^\n:]*)*)', content, re.IGNORECASE)
            info['skills'] = skills_match.group(1).strip() if skills_match else "Technical skills relevant to the position"
            
            # Extract importance
            importance_match = re.search(r'Why Important:\s*([^\n]+(?:\n[^\n:]*)*)', content, re.IGNORECASE)
            info['importance'] = importance_match.group(1).strip() if importance_match else "Essential for career advancement"
            
            # Extract phase information
            if "foundation" in content.lower():
                info['phase'] = "Foundation"
            elif "intermediate" in content.lower():
                info['phase'] = "Intermediate"
            elif "advanced" in content.lower():
                info['phase'] = "Advanced"
            else:
                info['phase'] = "Learning Phase"
            
            return info

        def format_section_content(content):
            """Format bullet points and lists in section content"""
            lines = content.split('\n')
            formatted_lines = []
            
            for line in lines:
                line = line.strip()
                if line:
                    # Add bullet point if not already present
                    if not line.startswith(('•', '-', '*', '✓')):
                        line = f"• {line}"
                    formatted_lines.append(f"<div style='margin: 5px 0; padding: 5px 0;'>{line}</div>")
            
            return ''.join(formatted_lines) if formatted_lines else content

        plan_bullets = format_learning_plan(learning_plan)

        return analysis_output, resume_bullets, plan_bullets
    except Exception as e:
        return f"⚠️ Error: {str(e)}", "", ""

# ========== Gradio UI ==========

with gr.Blocks() as demo:
    gr.Markdown("## 🧑‍💼 AI Career Mentor\nUpload your resume and job description to get tailored career insights.")

    with gr.Row():
        resume_pdf = gr.File(label="📄 Upload Resume (PDF)", type="filepath")
        job_desc = gr.Textbox(label="💼 Paste Job Description", placeholder="Paste the job description here...", lines=20)

    analyze_btn = gr.Button("🚀 Analyze Resume")


    with gr.Tabs():
        with gr.Tab("📊 JD Analysis"):
            jd_output = gr.HTML(label="Matching & Missing Skills", elem_id="jd_output", elem_classes="scrollable-output")
        with gr.Tab("📝 Improved Resume"):
            resume_output = gr.HTML(label="Main Points to Add to Resume", elem_id="resume_output", elem_classes="scrollable-output")
        with gr.Tab("📚 Learning Plan"):
            plan_output = gr.HTML(label="Step-by-step Plan", elem_id="plan_output", elem_classes="scrollable-output")

    analyze_btn.click(
        analyze_resume,
        inputs=[resume_pdf, job_desc],
        outputs=[jd_output, resume_output, plan_output]
    )
    gr.HTML("""
    <style>
    /* Dark Theme for Output Areas */
    #jd_output, #resume_output, #plan_output {
        height: 500px !important;
        max-height: 500px !important;
        overflow-y: auto !important;
        border: 2px solid #4b5563 !important;
        border-radius: 12px !important;
        padding: 20px !important;
        background: #1f2937 !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
        line-height: 1.6 !important;
        color: #f9fafb !important;
        font-size: 14px !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3) !important;
    }
    
    /* Ensure all text inside is light colored */
    #jd_output *, #resume_output *, #plan_output * {
        color: #f9fafb !important;
    }
    
    /* Style headings - bright colors for dark theme */
    #jd_output h3, #resume_output h3, #plan_output h3 {
        color: #60a5fa !important;
        font-size: 18px !important;
        font-weight: bold !important;
        margin: 15px 0 10px 0 !important;
        border-bottom: 2px solid #4b5563 !important;
        padding-bottom: 5px !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5) !important;
    }
    
    #jd_output h4, #resume_output h4, #plan_output h4 {
        color: #34d399 !important;
        font-size: 16px !important;
        font-weight: bold !important;
        margin: 10px 0 5px 0 !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5) !important;
    }
    
    /* Style lists */
    #jd_output ul, #resume_output ul, #plan_output ul {
        margin: 10px 0 !important;
        padding-left: 0 !important;
        list-style: none !important;
    }
    
    #jd_output li, #resume_output li, #plan_output li {
        margin: 8px 0 !important;
        padding: 12px !important;
        background: #374151 !important;
        border-left: 4px solid #60a5fa !important;
        border-radius: 6px !important;
        color: #e5e7eb !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.2) !important;
    }
    
    /* Style bold text - bright colors */
    #jd_output b, #resume_output b, #plan_output b,
    #jd_output strong, #resume_output strong, #plan_output strong {
        color: #fbbf24 !important;
        font-weight: bold !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5) !important;
    }
    
    /* Style divs - ensure visibility */
    #jd_output div, #resume_output div, #plan_output div {
        color: #e5e7eb !important;
    }
    
    /* Special styling for card backgrounds in dark theme */
    #jd_output div[style*="background"], #resume_output div[style*="background"], #plan_output div[style*="background"] {
        background: #4b5563 !important;
        border: 1px solid #6b7280 !important;
        color: #f3f4f6 !important;
    }
    
    /* Custom dark scrollbar */
    #jd_output::-webkit-scrollbar, #resume_output::-webkit-scrollbar, #plan_output::-webkit-scrollbar {
        width: 12px;
    }
    
    #jd_output::-webkit-scrollbar-track, #resume_output::-webkit-scrollbar-track, #plan_output::-webkit-scrollbar-track {
        background: #374151;
        border-radius: 6px;
    }
    
    #jd_output::-webkit-scrollbar-thumb, #resume_output::-webkit-scrollbar-thumb, #plan_output::-webkit-scrollbar-thumb {
        background: #6b7280;
        border-radius: 6px;
        border: 2px solid #374151;
    }
    
    #jd_output::-webkit-scrollbar-thumb:hover, #resume_output::-webkit-scrollbar-thumb:hover, #plan_output::-webkit-scrollbar-thumb:hover {
        background: #9ca3af;
    }
    
    /* Override any white backgrounds in generated content */
    #jd_output [style*="background: white"], #resume_output [style*="background: white"], #plan_output [style*="background: white"],
    #jd_output [style*="background:#ffffff"], #resume_output [style*="background:#ffffff"], #plan_output [style*="background:#ffffff"],
    #jd_output [style*="background: #ffffff"], #resume_output [style*="background: #ffffff"], #plan_output [style*="background: #ffffff"] {
        background: #4b5563 !important;
        color: #e5e7eb !important;
        border: 1px solid #6b7280 !important;
    }
    
    /* Override light colored text backgrounds */
    #jd_output [style*="background: #f"], #resume_output [style*="background: #f"], #plan_output [style*="background: #f"] {
        background: #374151 !important;
        color: #e5e7eb !important;
    }
    
    /* Style for gradient backgrounds - make them dark */
    #jd_output [style*="linear-gradient"], #resume_output [style*="linear-gradient"], #plan_output [style*="linear-gradient"] {
        background: linear-gradient(135deg, #374151 0%, #4b5563 100%) !important;
        color: #f3f4f6 !important;
    }
    </style>
    """)

demo.launch()


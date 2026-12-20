import streamlit as st

def show_documentation():
    st.title("📚 SearchPro Documentation")
    
    st.header("Getting Started")
    st.markdown("""
    1. **Model Setup**
        - Select Ollama (local) and pull `qwen3.5:4b` with `ollama pull qwen3.5:4b`,
          or select Google Gemini and enter your Google API key in the sidebar
        - Ollama defaults to `http://localhost:11434`; change the URL if needed
    
    2. **Running a Research Query**
        - Type a research question in the chat composer at the bottom of the page
        - Or choose one of the suggested research prompts
        - Watch as the AI team works through three phases:
            * 🔍 Research Phase
            * 📊 Analysis Phase
            * 📝 Writing Phase

    3. **Extracting PDF Text**
        - Expand "Attach a PDF" on the Research page
        - View or download the extracted text from all pages
    
    4. **Viewing Results**
        - The final report will appear below the research area
        - Download options:
            * Markdown format (.md)
            * Plain text format (.txt)
    
    5. **Managing Reports**
        - Access previous reports from the sidebar
        - Use the pencil button to rename a report or the trash button to delete it
        - Select "New research" to clear the current report
        - Each report is automatically saved for future reference
    """)
    
    st.header("Features")
    st.markdown("""
    - **Multi-Agent Research System**
        * Research Specialist
        * Data Analyst
        * Report Writer
    
    - **Automatic Caching**
        * All research results are cached
        * Quick access to previous reports
        * Rename or delete reports from the history list
    
    - **Export Options**
        * Markdown format with formatting
        * Plain text format without formatting
    
    - **Progress Tracking**
        * Real-time progress indicators
        * Phase completion notifications

    - **PDF Text Extraction**
        * Extract text across all pages of uploaded PDFs
        * View or download the extracted text
    """)
    
    st.header("Troubleshooting")
    st.markdown("""
    **Common Issues:**
    
    1. **Model Connection Error**
        - For Ollama, verify the Ollama server is running and `qwen3.5:4b` is pulled
        - Confirm the Ollama URL in the sidebar is correct
        - For Gemini, verify your API key and Gemini API access
    
    2. **No Results**
        - Try rephrasing your research topic
        - Ensure your topic is specific enough
        - Check your internet connection
    
    3. **Slow Response**
        - Complex topics may take longer to process
        - Pages are downloaded in parallel and stages run in a fixed order
        - Watch the workflow graph to see the current stage
        - If a job is queued, wait for the active job to finish
    """)
    
    st.header("Contact & Support")
    st.markdown("""
    - Report issues on GitHub
    - Contact: chunghavati@gmail.com
    - Version: 1.0.0
    """)
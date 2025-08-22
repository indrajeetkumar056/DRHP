import streamlit as st
from langchain_core.prompts import ChatPromptTemplate

def qna_tab(vectorstore, llm):
    st.markdown("""
    <div class="content-tabs">
        <div class="tab-header">
            <span class="tab-icon">❓</span>
            Q&A System
        </div>
        <div class="fade-in">
            <p style="font-size: 1.1rem; color: #2c3e50; margin-bottom: 2rem;">
                Ask questions about your DRHP document and get AI-powered answers using RAG technology.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Q&A Interface
    st.markdown("""
    <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin: 2rem 0;">
        <h3 style="color: #003366; margin-bottom: 1.5rem;">🔍 Ask Your Question</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Question input
    question = st.text_area(
        "Enter your question about the DRHP document:",
        placeholder="e.g., What are the key financial highlights? What litigation cases are mentioned? What are the risk factors?",
        height=120,
        help="Ask any question about the content in your uploaded document"
    )
    
    # Search options
    col1, col2 = st.columns([2, 1])
    
    with col1:
        search_k = st.slider(
            "Number of document chunks to search:",
            min_value=1,
            max_value=10,
            value=5,
            help="Higher values give more context but may be slower"
        )
    
    with col2:
        search_button = st.button("🔍 Search & Answer", type="primary", use_container_width=True)
    
    # Process question
    if search_button and question:
        with st.spinner("🔍 Searching through your document..."):
            try:
                # Get relevant documents
                retriever = vectorstore.as_retriever(search_kwargs={"k": search_k})
                docs = retriever.get_relevant_documents(question)
                
                if not docs:
                    st.markdown("""
                    <div class="message-info">
                        <strong>ℹ️ No relevant content found</strong><br>
                        Try rephrasing your question or using different keywords.
                    </div>
                    """, unsafe_allow_html=True)
                    return
                
                # Prepare context
                context = "\n\n".join(
                    [f"(Page {doc.metadata.get('page', 'Unknown')+1}) {doc.page_content}" 
                     for doc in docs]
                )
                
                # Create prompt
                qa_prompt = ChatPromptTemplate.from_template("""
                You are a helpful assistant analyzing a DRHP (Draft Red Herring Prospectus) document.
                
                Context from the document:
                {context}
                
                Question: {question}
                
                Instructions:
                - Answer based ONLY on the provided context
                - If the information is not in the context, say "This information is not found in the provided document context"
                - Include page numbers when referencing specific information
                - Be concise but informative
                - Use bullet points for lists when appropriate
                
                Answer:
                """)
                
                # Get answer
                answer = llm.invoke(qa_prompt.format(context=context, question=question))
                
                # Display results
                st.markdown("""
                <div style="background: linear-gradient(135deg, #e8f5e8 0%, #d4edda 100%); padding: 2rem; border-radius: 15px; border-left: 5px solid #28a745; margin: 2rem 0;">
                    <h4 style="color: #155724; margin-bottom: 1rem;">💡 Answer</h4>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(answer.content)
                
                # Show source documents
                with st.expander("📚 Source Documents (Click to view)"):
                    st.write("**Documents used to generate this answer:**")
                    for i, doc in enumerate(docs, 1):
                        st.markdown(f"""
                        **Document {i}** (Page {doc.metadata.get('page', 'Unknown')+1}):
                        ```
                        {doc.page_content[:300]}...
                        ```
                        """)
                
                # Download answer
                st.download_button(
                    label="📥 Download Answer",
                    data=f"Question: {question}\n\nAnswer: {answer.content}",
                    file_name="qna_answer.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.markdown(f"""
                <div class="message-error">
                    <strong>❌ Error occurred</strong><br>
                    {str(e)}
                </div>
                """, unsafe_allow_html=True)
    
    elif search_button and not question:
        st.markdown("""
        <div class="message-info">
            <strong>ℹ️ Please enter a question</strong><br>
            Type your question in the text area above to get started.
        </div>
        """, unsafe_allow_html=True)
    
    # Example questions
    st.markdown("""
    <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin: 2rem 0;">
        <h3 style="color: #003366; margin-bottom: 1.5rem;">💡 Example Questions</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem;">
            <div style="background: #f8f9fa; padding: 1rem; border-radius: 10px; border-left: 4px solid #FF9933;">
                <strong style="color: #003366;">📊 Financial Questions</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>What is the total revenue for the last fiscal year?</li>
                    <li>What are the key financial ratios?</li>
                    <li>What is the debt-to-equity ratio?</li>
                </ul>
            </div>
            
            <div style="background: #f8f9fa; padding: 1rem; border-radius: 10px; border-left: 4px solid #28a745;">
                <strong style="color: #003366;">📋 Compliance Questions</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>What litigation cases are mentioned?</li>
                    <li>What are the regulatory risks?</li>
                    <li>What compliance certifications exist?</li>
                </ul>
            </div>
            
            <div style="background: #f8f9fa; padding: 1rem; border-radius: 10px; border-left: 4px solid #17a2b8;">
                <strong style="color: #003366;">🏢 Business Questions</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>What is the company's business model?</li>
                    <li>Who are the key competitors?</li>
                    <li>What are the growth strategies?</li>
                </ul>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Tips for better questions
    st.markdown("""
    <div style="background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%); padding: 1.5rem; border-radius: 15px; border-left: 5px solid #ffc107; margin: 2rem 0;">
        <h4 style="color: #856404; margin-bottom: 1rem;">💡 Tips for Better Questions</h4>
        <ul style="color: #856404; line-height: 1.6;">
            <li><strong>Be specific:</strong> Instead of "What about finances?", ask "What is the revenue growth rate?"</li>
            <li><strong>Use keywords:</strong> Include relevant terms like "revenue", "litigation", "risk factors"</li>
            <li><strong>Ask for comparisons:</strong> "How does this year compare to last year?"</li>
            <li><strong>Request summaries:</strong> "Summarize the key risk factors"</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
        

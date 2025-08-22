import streamlit as st
import pandas as pd
import io
from langchain_core.prompts import ChatPromptTemplate

# ============================================================================
# OLD CODE - COMMENTED OUT (KEEPING FOR REFERENCE)
# ============================================================================
# Note: The old PDF parsing code has been commented out to avoid linter errors
# The functionality has been replaced with RAG-based analysis below
# ============================================================================

def finance_tab(vectorstore, llm):
    st.markdown("""
    <div class="content-tabs">
        <div class="tab-header">
            <span class="tab-icon">📊</span>
            Finance Analysis
        </div>
        <div class="fade-in">
            <p style="font-size: 1.1rem; color: #2c3e50; margin-bottom: 2rem;">
                Extract and analyze financial data from your DRHP document using RAG technology.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Finance Analysis Interface
    st.markdown("""
    <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin: 2rem 0;">
        <h3 style="color: #003366; margin-bottom: 1.5rem;">🔍 Financial Data Extraction</h3>
        <p style="color: #2c3e50; margin-bottom: 1.5rem;">
            This tool will search for and extract key financial information including:
        </p>
        <ul style="color: #2c3e50; line-height: 1.8; margin-left: 1rem;">
            <li><strong>Revenue from operations</strong> - Core business revenue data</li>
            <li><strong>Other income</strong> - Additional income sources</li>
            <li><strong>Total income</strong> - Combined income figures</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Analysis options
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
        analyze_button = st.button("🔍 Extract Financial Data", type="primary", use_container_width=True)
    
    # Process financial analysis
    if analyze_button:
        with st.spinner("🔍 Searching for financial data..."):
            try:
                # Finance search prompt
                finance_prompt = """
                Extract the following financial data from the document:
                - Revenue from operations
                - Other income
                - Total income

                ⚠️ Rules:
                - Use the EXACT column headers as in the PDF (like '31-Mar-2023', '31-Mar-2024', etc.).
                - Do NOT rename them to Year-1, Year-2 etc.
                - Return only the table in markdown format.
                """

                # Get relevant documents
                retriever = vectorstore.as_retriever(search_kwargs={"k": search_k})
                docs = retriever.get_relevant_documents(finance_prompt)
                
                if not docs:
                    st.markdown("""
                    <div class="message-info">
                        <strong>ℹ️ No financial data found</strong><br>
                        The document might not contain the expected financial information or try adjusting the search parameters.
                    </div>
                    """, unsafe_allow_html=True)
                    return
                
                # Prepare context
                context = "\n\n".join(
                    [f"(Page {doc.metadata.get('page', 'Unknown')+1}) {doc.page_content}" 
                     for doc in docs]
                )
                
                # Create prompt
                prompt = ChatPromptTemplate.from_template(
                    "You are a financial analyst.\n\n"
                    "Context:\n{context}\n\n"
                    "Question:\n{question}\n\n"
                    "⚠️ Return ONLY a markdown table with column headers exactly as in the PDF."
                ).format(context=context, question=finance_prompt)
                
                # Get answer
                answer = llm.invoke(prompt)
                
                # Display results
                st.markdown("""
                <div style="background: linear-gradient(135deg, #e8f5e8 0%, #d4edda 100%); padding: 2rem; border-radius: 15px; border-left: 5px solid #28a745; margin: 2rem 0;">
                    <h4 style="color: #155724; margin-bottom: 1rem;">📊 Extracted Financial Data</h4>
                </div>
                """, unsafe_allow_html=True)
                
                # Show raw answer
                st.markdown("**Raw Extraction Result:**")
                st.markdown(answer.content)
                
                # Try to parse as table
                try:
                    # Convert markdown table to DataFrame
                    df = pd.read_csv(io.StringIO(answer.content), sep="|", engine="python")
                    
                    # Clean up the DataFrame
                    df = df.dropna(axis=1, how="all")
                    df.columns = [c.strip() for c in df.columns]
                    df = df.applymap(lambda x: str(x).strip() if isinstance(x, str) else x)
                    
                    # Remove separator row (---)
                    df = df[~df.iloc[:,0].str.contains("---", na=False)]
                    
                    # Detect first column (usually "Particulars")
                    first_col = df.columns[0]
                    df.set_index(first_col, inplace=True)
                    
                    # Keep only year columns (ignore "%" cols)
                    year_cols = [c for c in df.columns if "Mar" in c and "%" not in c]
                    
                    if year_cols:
                        # Convert values to numeric
                        for col in year_cols:
                            df[col] = pd.to_numeric(df[col].str.replace(",",""), errors="coerce")
                        
                        # Build formatted DataFrame with YoY deviation
                        formatted = pd.DataFrame(index=df.index)
                        yoy = pd.DataFrame(index=df.index)
                        
                        for i, col in enumerate(year_cols):
                            if i == 0:
                                formatted[col] = df[col].apply(lambda x: f"{x:,.2f}" if pd.notna(x) else "")
                                yoy[col] = 0.0
                            else:
                                prev = year_cols[i - 1]
                                
                                def format_cell(row):
                                    if pd.notna(row[col]) and pd.notna(row[prev]) and row[prev] != 0:
                                        deviation = (row[col] - row[prev]) / row[prev] * 100
                                        yoy.at[row.name, col] = deviation
                                        return f"{row[col]:,.2f} ({deviation:+.1f}%)"
                                    elif pd.notna(row[col]):
                                        return f"{row[col]:,.2f}"
                                    return ""
                                
                                formatted[col] = df.apply(format_cell, axis=1)
                        
                        # Style with colors
                        def highlight(val, dev):
                            if isinstance(val, str) and "(" in val and "%" in val:
                                if dev > 0:
                                    return "color: green; font-weight: bold;"
                                elif dev < 0:
                                    return "color: red; font-weight: bold;"
                            return ""
                        
                        styled = formatted.style.apply(
                            lambda col: [highlight(val, yoy.loc[idx, col.name]) for idx, val in col.items()],
                            axis=0
                        )
                        
                        st.markdown("""
                        <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin: 2rem 0;">
                            <h4 style="color: #003366; margin-bottom: 1.5rem;">📌 Income Statement with YoY Deviation</h4>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.dataframe(styled, use_container_width=True)
                        
                        # Download options
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.download_button(
                                label="📥 Download Raw Data (CSV)",
                                data=df.to_csv(),
                                file_name="financial_data.csv",
                                mime="text/csv"
                            )
                        
                        with col2:
                            st.download_button(
                                label="📥 Download Formatted Data (CSV)",
                                data=formatted.to_csv(),
                                file_name="formatted_financial_data.csv",
                                mime="text/csv"
                            )
                    else:
                        st.warning("⚠️ No year columns found in the extracted data. The table format might be different than expected.")
                        
                except Exception as e:
                    st.markdown(f"""
                    <div class="message-info">
                        <strong>ℹ️ Table parsing note</strong><br>
                        Could not parse the extracted data as a table. This might be due to the format of the financial data in your document.
                    </div>
                    """, unsafe_allow_html=True)
                    st.error(f"Table parsing error: {str(e)}")
                
                # Show source documents
                with st.expander("📚 Source Documents (Click to view)"):
                    st.write("**Documents used for financial data extraction:**")
                    for i, doc in enumerate(docs, 1):
                        st.markdown(f"""
                        **Document {i}** (Page {doc.metadata.get('page', 'Unknown')+1}):
                        ```
                        {doc.page_content[:300]}...
                        ```
                        """)
                
            except Exception as e:
                st.markdown(f"""
                <div class="message-error">
                    <strong>❌ Error occurred during analysis</strong><br>
                    {str(e)}
                </div>
                """, unsafe_allow_html=True)
    
    # Financial analysis tips
    st.markdown("""
    <div style="background: white; padding: 2rem; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin: 2rem 0;">
        <h3 style="color: #003366; margin-bottom: 1.5rem;">💡 Financial Analysis Tips</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem;">
            <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #FF9933;">
                <strong style="color: #003366;">📊 What to Look For</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>Revenue trends over multiple years</li>
                    <li>Income growth patterns</li>
                    <li>Seasonal variations</li>
                    <li>Year-over-year comparisons</li>
                </ul>
            </div>
            
            <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #28a745;">
                <strong style="color: #003366;">🔍 Analysis Features</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>Automatic YoY deviation calculation</li>
                    <li>Color-coded growth indicators</li>
                    <li>Downloadable data formats</li>
                    <li>Source document references</li>
                </ul>
            </div>
            
            <div style="background: #f8f9fa; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #17a2b8;">
                <strong style="color: #003366;">📈 Interpretation</strong>
                <ul style="color: #2c3e50; margin-top: 0.5rem;">
                    <li>Green: Positive growth</li>
                    <li>Red: Negative growth</li>
                    <li>Numbers in millions (₹)</li>
                    <li>Percentage change shown</li>
                </ul>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

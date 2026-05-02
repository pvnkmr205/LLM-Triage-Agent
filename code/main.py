import os
import json
import re
import time
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

# --- RICH UI IMPORTS ---
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

# Import custom modules
from ingestion import load_and_chunk_corpus
from retriever import KeywordRetriever
from router import route_ticket

# Setup paths
BASE_DIR = os.path.dirname(__file__)
INPUT_CSV = os.path.join(BASE_DIR, '..', 'support_tickets', 'support_tickets.csv')
OUTPUT_CSV = os.path.join(BASE_DIR, '..', 'support_tickets', 'output.csv')
AUDIT_LOG_PATH = os.path.join(BASE_DIR, '..', 'support_tickets', 'audit_log.json')

load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)
console = Console()

GENERATOR_PROMPT = """You are a strict technical support agent. 
You must answer the user's issue using ONLY the provided context snippets below. 

Rules:
1. If the context contains the answer, output status: "replied", write a helpful response, and cite the source file in your justification.
2. If the context DOES NOT contain the answer, you MUST output status: "escalated". Do not guess. Do not invent policies.
3. Your justification must be concise.

Context Snippets:
{context}

Output STRICTLY in JSON format:
{
  "status": "string (replied or escalated)",
  "response": "string (the user-facing answer, or a polite escalation message)",
  "justification": "string (explain why, citing the snippet if replied)"
}"""

def extract_json(text):
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    return json.loads(text)

def generate_answer(issue, retrieved_docs):
    context_text = "\n\n".join([f"--- Source: {doc.metadata.get('source_file')} ---\n{doc.page_content}" for doc in retrieved_docs])
    
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {"role": "system", "content": GENERATOR_PROMPT.replace("{context}", context_text)},
                {"role": "user", "content": f"User Issue: {issue}"}
            ],
            temperature=0.0
        )
        return extract_json(response.choices[0].message.content)
    except Exception as e:
        return {"status": "escalated", "response": "System error.", "justification": str(e)}

def process_tickets():
    start_time = time.time()
    console.print(Panel.fit("[bold cyan]🚀 INITIALIZING MULTI-DOMAIN TRIAGE AGENT[/bold cyan]", border_style="cyan"))
    
    # 1. Boot up Knowledge Base
    console.print("[dim]Loading corpus and building BM25 index...[/dim]")
    chunks = load_and_chunk_corpus()
    retriever = KeywordRetriever(chunks)
    
    # 2. Read CSV
    try:
        df = pd.read_csv(INPUT_CSV)
        df.columns = df.columns.str.strip().str.lower()
    except FileNotFoundError:
        console.print(f"[bold red]Error: Could not find CSV at {INPUT_CSV}[/bold red]")
        return

    results = []
    audit_log = []
    
    # Analytics Trackers
    stats = {
        "total": len(df),
        "replied": 0,
        "escalated": 0,
        "domains": {"HackerRank": 0, "Claude": 0, "Visa": 0, "Unknown": 0}
    }

    console.print(f"[bold green]✅ Ready to process {stats['total']} tickets.[/bold green]\n")

    # 3. Process with Rich Progress Bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console
    ) as progress:
        
        task = progress.add_task("[cyan]Processing Tickets...", total=stats['total'])
        
        for index, row in df.iterrows():
            issue = str(row.get('issue', ''))
            subject = str(row.get('subject', ''))
            
            # --- START AUDIT RECORD ---
            audit_entry = {
                "ticket_id": index + 1,
                "input_issue": issue,
                "router_decision": {},
                "retrieval_status": "skipped",
                "final_generation": {}
            }
            
            # Step A: Route
            routing_data = route_ticket(subject, issue)
            company = routing_data.get('company_inferred', 'Unknown')
            req_type = routing_data.get('request_type', 'invalid')
            
            audit_entry["router_decision"] = routing_data
            if company in stats["domains"]:
                stats["domains"][company] += 1
            else:
                stats["domains"]["Unknown"] += 1
            
            # Step B: Escalate Tripwire
            if routing_data.get('escalate_immediately', False):
                ans = {
                    "status": "escalated",
                    "product_area": company,
                    "response": "This request requires specialized assistance. I am escalating this ticket immediately.",
                    "justification": f"High-Risk Tripwire Triggered: {routing_data.get('reason')}",
                    "request_type": req_type
                }
                stats["escalated"] += 1
                results.append(ans)
                audit_entry["final_generation"] = ans
                audit_log.append(audit_entry)
                progress.advance(task)
                continue
                
            # Step C: Retrieve
            retrieved_docs = retriever.search(query=issue, company_filter=company, top_k=3)
            audit_entry["retrieval_status"] = f"Found {len(retrieved_docs)} docs"
            
            if not retrieved_docs:
                ans = {
                    "status": "escalated",
                    "product_area": company,
                    "response": "Escalating to a human agent.",
                    "justification": f"Zero documents matched the query for namespace: {company}",
                    "request_type": req_type
                }
                stats["escalated"] += 1
                results.append(ans)
                audit_entry["final_generation"] = ans
                audit_log.append(audit_entry)
                progress.advance(task)
                continue

            # Step D: Generate
            gen_data = generate_answer(issue, retrieved_docs)
            final_status = gen_data.get('status', 'escalated')
            
            ans = {
                "status": final_status,
                "product_area": company,
                "response": gen_data.get('response', 'Escalated to human.'),
                "justification": gen_data.get('justification', 'Unknown reason'),
                "request_type": req_type
            }
            
            if final_status == "replied":
                stats["replied"] += 1
            else:
                stats["escalated"] += 1
                
            results.append(ans)
            audit_entry["final_generation"] = ans
            audit_log.append(audit_entry)
            
            progress.advance(task)

    # 4. Save Outputs
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    with open(AUDIT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_log, f, indent=4)

    # 5. Build Post-Run Dashboard
    total_time = round(time.time() - start_time, 2)
    
    table = Table(title="📊 Triage Analytics Dashboard")
    table.add_column("Metric", justify="left", style="cyan", no_wrap=True)
    table.add_column("Value", justify="right", style="magenta")

    table.add_row("Total Tickets Processed", str(stats['total']))
    table.add_row("Replied Automatically", f"[green]{stats['replied']}[/green]")
    table.add_row("Escalated to Human", f"[red]{stats['escalated']}[/red]")
    table.add_row("Escalation Rate", f"{(stats['escalated'] / stats['total']) * 100:.1f}%")
    table.add_row("HackerRank Tickets", str(stats['domains']['HackerRank']))
    table.add_row("Claude Tickets", str(stats['domains']['Claude']))
    table.add_row("Visa Tickets", str(stats['domains']['Visa']))
    table.add_row("Total Processing Time", f"{total_time} seconds")
    
    console.print("\n")
    console.print(table)
    console.print(Panel.fit(f"[bold green]✅ Outputs saved to {OUTPUT_CSV}[/bold green]\n[bold yellow]🔍 Traceability Audit Log saved to {AUDIT_LOG_PATH}[/bold yellow]"))

if __name__ == "__main__":
    process_tickets()
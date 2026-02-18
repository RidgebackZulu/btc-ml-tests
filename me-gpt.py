import random
import time
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from datetime import datetime

console = Console()

# Fake threat input samples
threat_samples = [
    "Suspicious login from Belarus with high CPU usage",
    "User downloaded .exe from unknown source",
    "Encrypted DNS requests detected from internal network",
    "Multiple failed SSH logins from Russia",
    "Unusual outbound traffic at 3 AM",
    "Browser hijack attempt on finance team member"
]

# AI "analysis" logic
def analyze_threat(threat):
    keywords = {
        "Belarus": 6, "Russia": 7, "DNS": 5,
        "SSH": 8, "exe": 4, "3 AM": 6,
        "finance": 7, "encrypted": 5, "hijack": 9
    }
    score = sum(severity for word, severity in keywords.items() if word in threat)
    return min(score + random.randint(0, 3), 10)

# Simulate "threat detection"
def detect_and_respond(threat):
    console.print(Panel(f"[bold cyan]THREAT DETECTED[/bold cyan]\n\n[italic]{threat}[/italic]"), style="red")
    severity = analyze_threat(threat)
    console.print(f"\nAnalyzing threat...", style="yellow")
    time.sleep(1.2)

    console.print(f"\n[bold magenta]AI Severity Score:[/bold magenta] {severity}/10")

    if severity >= 7:
        console.print("[bold red]Suggested Action:[/bold red] Initiate containment and block IP\n", style="bold")
    elif 4 <= severity < 7:
        console.print("[bold yellow]Suggested Action:[/bold yellow] Alert SOC and monitor\n", style="yellow")
    else:
        console.print("[bold green]Suggested Action:[/bold green] Log and review during routine audit\n", style="green")

    log_threat(threat, severity)

def log_threat(threat, severity):
    with open("threat_log.txt", "a") as log_file:
        timestamp = datetime.now().isoformat()
        log_file.write(f"{timestamp} | {threat} | Severity: {severity}\n")

    console.print(f"[dim]Logged to threat_log.txt[/dim]\n")

# Interactive loop
def run_threat_hunter():
    console.print(Panel("[bold green]Welcome to ThreatHunter AI[/bold green]", title="Cyber Sentinel v1.0", style="blue"))
    while True:
        threat = random.choice(threat_samples)
        detect_and_respond(threat)

        again = console.input("[bold cyan]Scan another? (y/n): [/bold cyan]").strip().lower()
        if again != 'y':
            console.print("\n[bold]Session ended. Stay vigilant, commander.[/bold]")
            break

if __name__ == "__main__":
    run_threat_hunter()

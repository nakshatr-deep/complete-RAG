"""Shared sample datasets used across the Complete RAG lessons and experiments."""

# ---------------------------------------------------------------------------
# Dataset 1: ACME Corporation Enterprise Corpus (Class 7 - First Principles)
# 5 core documents + 12 realistic distractor documents = 17 documents total.
# Designed to test single-doc lookup, exact literal matching (dates/commands/IDs),
# and cross-document synthesis under realistic distractor noise.
# ---------------------------------------------------------------------------

CORE_ACME_DOCUMENTS = [
    {
        "title": "Company Q3 2024 Report",
        "source": "q3_report.pdf",
        "year": 2024,
        "quarter": "Q3",
        "department": "finance",
        "content": """
Q3 2024 Financial Results — ACME Corporation

Revenue and Growth
ACME Corporation reported total revenue of $4.2 billion for Q3 2024, representing a 12% increase year-over-year. The cloud services division was the primary growth driver, contributing $2.1 billion, up 28% from the same period last year. Hardware sales remained flat at $1.4 billion, while consulting services brought in $700 million, a 5% decline attributed to reduced enterprise spending.

Employee Growth
The company added 1,847 new employees during Q3, bringing total headcount to 34,500. Engineering teams grew by 1,200, with significant hiring in the AI and machine learning divisions. The company opened new offices in Austin, Texas and Bangalore, India to accommodate growth.

Product Launches
ACME launched three major products in Q3: CloudSync Pro (enterprise file synchronization), ACME Shield (zero-trust security platform), and DataFlow 2.0 (real-time analytics engine). CloudSync Pro achieved 50,000 enterprise customers within its first month. ACME Shield received FedRAMP authorization, opening government sector opportunities.

Challenges and Risks
Supply chain constraints continued to impact hardware margins, with gross margin declining to 34% from 38% in Q2. The company faces increasing competition in the cloud services market from major players. Additionally, regulatory scrutiny in the EU around data privacy may impact expansion plans.

Outlook
Management expects Q4 revenue of $4.5-4.7 billion, with continued strong growth in cloud services offsetting hardware softness. The company plans to invest $800 million in R&D during Q4, with a focus on AI capabilities.
""",
    },
    {
        "title": "Employee Handbook — Remote Work Policy",
        "source": "handbook_remote.pdf",
        "year": 2024,
        "quarter": "Q1",
        "department": "hr",
        "content": """
Remote Work Policy — ACME Corporation Employee Handbook, Section 4.3

Eligibility
All full-time employees who have completed their 90-day probationary period are eligible for remote work arrangements. Contractors and part-time employees must receive written approval from their department head. Employees in customer-facing roles requiring physical presence (retail, field service) are exempt from this policy.

Work Schedule
Remote employees must maintain core hours of 10:00 AM to 3:00 PM in their designated time zone. Outside of core hours, employees may structure their work schedule flexibly, provided they complete their standard 40-hour work week. All meetings during core hours are mandatory unless pre-approved absence is granted.

Equipment and Expenses
The company provides a one-time home office stipend of $1,500 for new remote workers. This covers desk, chair, and peripherals. IT will provide a company laptop and monitor. Internet expenses are reimbursed up to $75 per month with receipt submission through the expense portal.

Performance and Accountability
Remote employees are evaluated using the same performance metrics as in-office staff. Managers conduct weekly 1:1 check-ins and quarterly performance reviews. Employees who fail to meet performance expectations may be required to return to in-office work.

Security Requirements
All remote workers must use the company VPN for accessing internal systems. Two-factor authentication is mandatory. Work must be performed from a private, secure location — public wifi networks are prohibited for accessing company systems without VPN protection.
""",
    },
    {
        "title": "Engineering Wiki — Authentication System",
        "source": "wiki_auth.pdf",
        "year": 2024,
        "quarter": "Q3",
        "department": "engineering",
        "content": """
Authentication System Architecture — Engineering Wiki

Overview
ACME's authentication system uses a microservices architecture with three core components: AuthGateway (the entry point), TokenService (JWT issuance and validation), and IdentityProvider (user credential management). The system handles approximately 2.3 million authentication requests per day.

AuthGateway
The AuthGateway is a Node.js service running on Kubernetes. It receives all authentication requests, performs initial rate limiting (100 requests per minute per IP), and routes to the appropriate authentication flow. Supported flows include: password-based login, OAuth 2.0 (Google, GitHub, Microsoft), SAML for enterprise SSO, and magic link email authentication.

TokenService
TokenService issues JWTs with a 15-minute access token lifetime and 7-day refresh token lifetime. Tokens are signed using RS256 with rotating keys (rotated every 30 days). The service maintains a token blacklist in Redis for immediate revocation. Token refresh requires presenting a valid refresh token and passes through fraud detection checks.

IdentityProvider
The IdentityProvider stores user credentials in PostgreSQL with bcrypt hashing (cost factor 12). It supports MFA via TOTP (Google Authenticator) and WebAuthn (hardware keys). Password requirements: minimum 12 characters, at least one uppercase, one number, one special character. Account lockout occurs after 5 failed attempts with a 30-minute cooldown.

Known Issues
- Token blacklist in Redis is not replicated across regions (tracked in JIRA AUTH-2847). Revoked tokens may remain valid for up to 60 seconds in non-primary regions.
- SAML integration with Okta has intermittent timeout issues during peak hours (AUTH-3021).
- The magic link flow does not enforce rate limiting separately from password-based login, allowing potential abuse (AUTH-3156).

Recent Changes
- 2024-09-15: Migrated from HS256 to RS256 token signing
- 2024-08-20: Added WebAuthn support for hardware key MFA
- 2024-07-01: Increased bcrypt cost factor from 10 to 12
""",
    },
    {
        "title": "Engineering Wiki — Deployment Process",
        "source": "wiki_deploy.pdf",
        "year": 2024,
        "quarter": "Q3",
        "department": "engineering",
        "content": """
Deployment Process — Engineering Wiki

Overview
ACME uses a continuous deployment pipeline managed through GitHub Actions and ArgoCD. All services deploy to Kubernetes clusters across three regions: us-east-1, eu-west-1, and ap-southeast-1. Deployments follow a canary release pattern with automated rollback.

Pipeline Stages
1. PR Merge: Code merged to main triggers the pipeline
2. Build: Docker image built, tagged with git SHA
3. Test: Unit tests, integration tests, and security scanning (Snyk)
4. Stage: Deployed to staging environment for 30 minutes of automated end-to-end tests
5. Canary: 5% of production traffic routed to new version
6. Monitor: 15-minute observation window checking error rates, latency, and resource usage
7. Rollout: Gradual increase to 25%, 50%, 100% over 45 minutes
8. Verify: Post-deployment smoke tests

Rollback
Automatic rollback triggers if: error rate exceeds 1% (baseline + 0.5%), p99 latency exceeds 500ms, or memory usage exceeds 80% of pod limits. Manual rollback can be initiated by any on-call engineer through the ArgoCD dashboard or via Slack command: /deploy rollback [service] [version].

Hotfix Process
For critical production issues (P0/P1), engineers can bypass the staging environment. Hotfix PRs require approval from two senior engineers and the on-call lead. The canary phase is shortened to 5 minutes with heightened monitoring alerts.

Freeze Periods
Code freezes are enforced during: major product launches (48 hours before and 24 hours after), Black Friday / Cyber Monday week, and end-of-quarter financial reporting periods. Emergency hotfixes are exempt from freezes with VP-level approval.
""",
    },
    {
        "title": "Board Meeting Notes — AI Strategy",
        "source": "board_ai_strategy.pdf",
        "year": 2024,
        "quarter": "Q4",
        "department": "executive",
        "content": """
Board Meeting Minutes — AI Strategy Discussion, October 2024

Attendees: CEO, CTO, CFO, VP Engineering, VP Product, Board Members

AI Investment Overview
The CTO presented ACME's AI strategy for 2025, requesting a $500 million investment over 18 months. The proposal includes: $200M for AI infrastructure (GPU clusters, training pipelines), $150M for AI product development (embedding AI features across the product suite), $100M for AI talent acquisition (target: 500 ML engineers), and $50M for strategic AI partnerships and acquisitions.

Current AI Capabilities
ACME currently uses AI in three areas: CloudSync Pro's intelligent file categorization (using fine-tuned BERT models), customer support chatbot handling 40% of tier-1 tickets, and DataFlow 2.0's anomaly detection engine. The CTO noted these are 'point solutions' and the company needs a platform approach.

Competitive Analysis
The board discussed competitor moves: TechCorp launched an AI assistant integrated across their entire suite. GlobalSoft acquired an AI startup for $2B. CloudFirst announced AI-powered security features similar to ACME Shield's roadmap. The consensus was that ACME risks falling behind without aggressive investment.

Board Discussion
The CFO raised concerns about the investment timeline, suggesting a phased approach with $300M in year one and $200M in year two, contingent on year-one milestones. Board Member Dr. Sarah Chen emphasized the need for responsible AI development, recommending an AI ethics board and third-party audits. Board Member James Wright questioned whether building in-house was more cost-effective than partnering with foundation model providers like OpenAI or Anthropic.

Resolution
The board approved a phased $500M AI investment with quarterly milestone reviews. An AI Ethics Advisory Board will be established within 60 days. The CTO will present a detailed technical roadmap at the December meeting.
""",
    },
]

DISTRACTOR_DOCUMENTS = [
    {
        "title": "Engineering Wiki — Logging and Monitoring",
        "source": "wiki_logging.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
Logging and Monitoring Standards — Engineering Wiki

Overview
All ACME services must emit structured logs in JSON format to the centralized logging platform (Datadog). Logs are retained for 90 days in hot storage and 1 year in cold storage. Each service must implement health check endpoints at /healthz and /readyz.

Log Levels
- ERROR: Unexpected failures requiring immediate attention
- WARN: Degraded functionality that doesn't block users
- INFO: Standard operational events (request received, job completed)
- DEBUG: Detailed diagnostic information, disabled in production by default

Metrics and Alerting
Services must expose Prometheus metrics on port 9090. Required metrics include: request_count, request_latency_seconds, error_rate, and active_connections. Alerts are configured in PagerDuty with escalation policies: P0 alerts page the on-call engineer immediately, P1 alerts page after 5 minutes if unacknowledged, P2 alerts create a Slack notification in #eng-alerts.

Dashboards
Each team maintains a service dashboard in Grafana showing the four golden signals: latency, traffic, errors, and saturation. Dashboards must be reviewed and updated quarterly. The SRE team provides dashboard templates for common service patterns.

Incident Response
When an alert fires, the on-call engineer has 15 minutes to acknowledge and 30 minutes to begin mitigation. All P0/P1 incidents require a post-mortem within 48 hours. Post-mortems are stored in Confluence under the Incident Reviews space. The blameless post-mortem format includes: timeline, impact assessment, root cause analysis, and action items with owners.

Audit Logging
All authentication events, permission changes, and data access events must be logged to the audit trail. Audit logs are immutable and retained for 7 years to comply with SOC 2 requirements. The audit logging service runs independently from application logging to ensure availability during outages.
""",
    },
    {
        "title": "Engineering Wiki — Database Standards",
        "source": "wiki_database.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
Database Standards and Practices — Engineering Wiki

Supported Databases
ACME's approved database technologies are: PostgreSQL 15+ for relational data, Redis 7+ for caching and session storage, MongoDB 6+ for document storage, and Amazon DynamoDB for high-throughput key-value workloads. Any new database technology requires Architecture Review Board approval.

Schema Management
All schema changes must go through a migration process using Flyway. Migrations are versioned and applied automatically during deployment. Backward-incompatible changes (column drops, type changes) require a two-phase migration: first deploy code that handles both schemas, then apply the breaking change in a subsequent release. Schema changes must be reviewed by the database team before merging.

Connection Pooling
All services must use PgBouncer for PostgreSQL connection pooling. Maximum connections per service are allocated based on traffic tier: Tier 1 (>10K RPM): 50 connections, Tier 2 (1K-10K RPM): 20 connections, Tier 3 (<1K RPM): 10 connections. Connection pool exhaustion triggers a P1 alert.

Backup and Recovery
PostgreSQL databases are backed up continuously using WAL archiving to S3. Point-in-time recovery is available for the last 30 days. Full snapshots are taken daily at 03:00 UTC. Recovery testing is performed quarterly — the database team restores a production backup to staging and verifies data integrity. RTO target is 1 hour, RPO target is 5 minutes.

Data Classification
All database tables must be tagged with a data classification level: PUBLIC, INTERNAL, CONFIDENTIAL, or RESTRICTED. RESTRICTED data (PII, financial records) requires encryption at rest using AES-256 and column-level encryption for sensitive fields. Access to RESTRICTED databases requires approval from the Data Governance team.
""",
    },
    {
        "title": "Engineering Wiki — API Design Guidelines",
        "source": "wiki_api.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
API Design Guidelines — Engineering Wiki

REST API Standards
All public APIs follow REST conventions with JSON request and response bodies. API versioning uses URL path versioning (e.g., /v1/users, /v2/users). Deprecation notices must be communicated 6 months before removal. All endpoints require authentication via Bearer tokens in the Authorization header.

Rate Limiting
Public APIs are rate limited to 1000 requests per minute per API key. Internal service-to-service calls use a separate rate limit of 10,000 RPM. Rate limit headers (X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset) must be included in all responses. Clients exceeding the rate limit receive a 429 Too Many Requests response with a Retry-After header.

Error Handling
Error responses follow the RFC 7807 Problem Details format. All errors include: type (URI reference), title (human-readable), status (HTTP status code), detail (specific explanation), and instance (URI of the specific occurrence). Internal errors must not leak implementation details — stack traces and internal service names are stripped from external responses.

Pagination
List endpoints use cursor-based pagination with the following query parameters: limit (default 20, max 100), cursor (opaque string), and order (asc/desc). Response includes next_cursor and has_more fields. Offset-based pagination is prohibited for datasets over 10,000 records due to performance degradation.

Documentation
All APIs must be documented using OpenAPI 3.0 specifications. Documentation is auto-generated and published to the API portal at api.acme.com/docs. Each endpoint must include: description, request/response schemas, example payloads, error codes, and rate limit information. API documentation is reviewed as part of the PR process.
""",
    },
    {
        "title": "Employee Handbook — Travel and Expenses Policy",
        "source": "handbook_travel.pdf",
        "year": 2024,
        "quarter": "Q1",
        "department": "hr",
        "content": """
Travel and Expenses Policy — ACME Corporation Employee Handbook, Section 5.1

Travel Authorization
All business travel must be pre-approved by the employee's direct manager via the TravelDesk portal. International travel requires additional approval from the department VP. Travel requests should be submitted at least 14 business days in advance. Emergency travel can be approved retroactively with VP sign-off within 48 hours of return.

Booking Standards
Flights must be booked through the corporate travel portal (managed by Corporate Travel Management). Economy class is standard for flights under 6 hours; premium economy is permitted for flights over 6 hours. Business class requires VP approval and is generally reserved for executive leadership. Hotel bookings should not exceed the GSA per diem rate for the destination city.

Expense Reimbursement
Employees must submit expense reports within 30 days of travel completion through the Concur expense system. Receipts are required for all expenses over $25. Meal expenses follow the company per diem: $75/day domestic, $100/day international. Alcohol is not reimbursable. Reimbursements are processed in the next payroll cycle following approval.

Company Credit Cards
Employees traveling more than 4 times per year are eligible for a corporate Amex card. Monthly statements must be reconciled within 10 business days. Personal charges on corporate cards must be flagged and reimbursed immediately. Misuse of corporate cards may result in card revocation and disciplinary action.

Mileage and Ground Transportation
Personal vehicle mileage is reimbursed at the current IRS rate ($0.67/mile for 2024). Ride-share services (Uber, Lyft) are preferred over rental cars for trips under 100 miles. Rental cars require manager approval and must include the company's insurance waiver. Parking and tolls are reimbursable with receipts.
""",
    },
    {
        "title": "Employee Handbook — Performance Review Process",
        "source": "handbook_performance.pdf",
        "year": 2024,
        "quarter": "Q1",
        "department": "hr",
        "content": """
Performance Review Process — ACME Corporation Employee Handbook, Section 6.2

Review Cycle
ACME conducts formal performance reviews twice per year: mid-year (June) and year-end (December). The mid-year review is a checkpoint focused on progress against goals and course correction. The year-end review is comprehensive and determines compensation adjustments, bonuses, and promotion eligibility.

Goal Setting
At the start of each fiscal year (January), employees work with their managers to set 3-5 measurable goals aligned with team and company objectives. Goals follow the SMART framework (Specific, Measurable, Achievable, Relevant, Time-bound). Goals are documented in Workday and can be adjusted at mid-year with manager approval.

Rating Scale
Employees are rated on a 5-point scale: Exceptional (5), Exceeds Expectations (4), Meets Expectations (3), Needs Improvement (2), and Unsatisfactory (1). Ratings are calibrated across teams during leadership calibration sessions to ensure consistency. A rating of 2 or below triggers a Performance Improvement Plan (PIP).

360 Feedback
Year-end reviews include 360 feedback from peers, direct reports (for managers), and cross-functional partners. Employees nominate 3-5 peers for feedback, and managers may add additional reviewers. Feedback is collected anonymously through Workday and shared with the employee during the review discussion.

Promotion Criteria
Promotions require: sustained high performance (rating of 4+ for two consecutive cycles), demonstrated capability at the next level, manager nomination, and skip-level approval. Promotion decisions are finalized during the February talent review. Off-cycle promotions require VP approval and are limited to exceptional circumstances.
""",
    },
    {
        "title": "Employee Handbook — Code of Conduct",
        "source": "handbook_conduct.pdf",
        "year": 2024,
        "quarter": "Q1",
        "department": "hr",
        "content": """
Code of Conduct — ACME Corporation Employee Handbook, Section 1.1

Core Values
ACME is committed to maintaining a workplace built on integrity, respect, and accountability. All employees, contractors, and partners are expected to uphold these standards in every interaction, whether with colleagues, customers, or the public.

Conflicts of Interest
Employees must disclose any personal, financial, or familial relationships that could influence business decisions. Outside employment is permitted with manager approval, provided it does not conflict with ACME responsibilities or involve competitors. Board positions at other companies require General Counsel approval. All conflicts must be reported through the Ethics Hotline or directly to the Compliance team.

Anti-Harassment Policy
ACME maintains a zero-tolerance policy for harassment, discrimination, and retaliation. This includes but is not limited to harassment based on race, gender, sexual orientation, religion, disability, age, or national origin. Employees who experience or witness harassment should report it to HR, their manager, or the anonymous Ethics Hotline (1-800-555-ACME). All reports are investigated promptly and confidentially.

Gifts and Entertainment
Employees may accept business gifts valued at $100 or less per occasion. Gifts exceeding $100 must be reported to the Compliance team. Government employees and officials may not be offered gifts of any value. Entertainment (meals, events) is permissible if it has a clear business purpose and does not create an obligation.

Confidentiality
All proprietary information, trade secrets, and non-public business data must be treated as confidential. Employees must not share confidential information outside the company without authorization. This obligation continues after employment ends. Breaches of confidentiality may result in termination and legal action.

Social Media
Employees may use personal social media but must not represent themselves as speaking for ACME unless authorized. Sharing confidential business information, internal discussions, or unreleased product details on social media is prohibited. The Communications team manages all official ACME social media accounts.
""",
    },
    {
        "title": "Q2 2024 Financial Report",
        "source": "q2_report.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "finance",
        "content": """
Q2 2024 Financial Results — ACME Corporation

Revenue Summary
ACME Corporation reported total revenue of $3.9 billion for Q2 2024, representing a 9% increase year-over-year. Cloud services revenue reached $1.8 billion, up 22% year-over-year. Hardware revenue was $1.5 billion, flat compared to Q2 2023. Consulting services contributed $600 million, down 8% due to project completion cycles.

Operating Margins
Gross margin for Q2 was 38%, down from 40% in Q1 due to increased hardware component costs. Operating expenses totaled $2.8 billion, with R&D spending at $650 million (17% of revenue). Sales and marketing expenses increased 12% to support the CloudSync Pro launch preparation. G&A expenses remained flat at $280 million.

Customer Metrics
Total enterprise customers grew to 28,000, up 15% year-over-year. Net revenue retention rate was 118%, indicating strong expansion within existing accounts. Customer acquisition cost decreased 8% due to improved marketing efficiency. Churn rate remained below 3% for the sixth consecutive quarter.

Workforce Update
Total headcount at end of Q2 was 32,653. The company hired 1,200 employees during the quarter, with 60% in engineering roles. The voluntary attrition rate was 8.5%, below the industry average of 12%. The company announced plans to open new offices in Austin and Bangalore in Q3.

Capital Allocation
The company generated $800 million in free cash flow during Q2. Share repurchases totaled $200 million. Capital expenditure was $350 million, primarily for data center expansion. The company maintains $4.2 billion in cash and equivalents with zero long-term debt.
""",
    },
    {
        "title": "Engineering Wiki — CI/CD Pipeline Configuration",
        "source": "wiki_cicd.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
CI/CD Pipeline Configuration Guide — Engineering Wiki

GitHub Actions Setup
All repositories must use the shared workflow templates in the .github/workflows directory of the platform-configs repository. Custom workflows require Platform Engineering team approval. Workflow runs are limited to 60 minutes; long-running jobs must be split into parallel stages. Self-hosted runners are available for builds requiring GPU access or specialized hardware.

Build Configuration
Docker images are built using multi-stage Dockerfiles to minimize image size. Base images must use the company-approved base (acme-base:latest) which includes security patches and monitoring agents. Images are scanned with Trivy for vulnerabilities — builds with CRITICAL or HIGH CVEs are blocked automatically. Images are pushed to the internal container registry at registry.acme.internal.

Test Requirements
All PRs must pass the following checks before merge: unit tests (minimum 80% coverage), integration tests, linting (ESLint for JS/TS, Black for Python), type checking (TypeScript strict mode, mypy for Python), and security scanning (Snyk for dependencies, Semgrep for code patterns). Flaky tests must be quarantined within 48 hours or the responsible team is paged.

Environment Management
ACME maintains four environments: development (auto-deployed on PR creation), staging (deployed on merge to main), canary (5% production traffic), and production. Environment variables and secrets are managed through HashiCorp Vault. Each environment has isolated database instances — production data never flows to non-production environments.

Artifact Management
Build artifacts (Docker images, npm packages, Python wheels) are stored in JFrog Artifactory with 90-day retention for development builds and indefinite retention for production releases. Artifact provenance is tracked using SLSA Level 3 attestations. Rollback artifacts are pre-cached in each deployment region for sub-minute rollback times.
""",
    },
    {
        "title": "Engineering Wiki — Service Mesh and Networking",
        "source": "wiki_networking.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
Service Mesh and Networking — Engineering Wiki

Service Discovery
All internal services register with Consul for service discovery. Service-to-service communication uses gRPC by default, with HTTP/REST as a fallback for legacy services. Service endpoints are resolved via DNS (service-name.acme.internal) with round-robin load balancing.

Istio Service Mesh
ACME uses Istio as the service mesh layer. All inter-service traffic is encrypted with mutual TLS (mTLS). Traffic policies are defined using Istio VirtualService and DestinationRule resources. Circuit breakers are configured with a 50% error threshold — when a downstream service exceeds this, requests are short-circuited for 30 seconds.

Network Policies
Kubernetes NetworkPolicies enforce least-privilege network access. By default, pods cannot communicate with each other unless explicitly allowed. Each service defines its allowed ingress and egress targets in a network-policy.yaml file reviewed during PR. External egress is blocked by default — services requiring external API access must request a firewall rule through the Security team.

Load Balancing
External traffic enters through AWS ALB (Application Load Balancer) with WAF (Web Application Firewall) rules. Internal traffic uses Kubernetes service load balancing. For latency-sensitive services, topology-aware routing directs traffic to the nearest available pod. Health checks run every 10 seconds with a 3-failure threshold for removing unhealthy pods.

DNS and Certificates
Internal DNS is managed through Route 53 private hosted zones. External DNS uses Cloudflare with automatic DNSSEC. TLS certificates are provisioned automatically through cert-manager using Let's Encrypt for external services and the internal CA for inter-service communication. Certificate rotation happens automatically 30 days before expiration.
""",
    },
    {
        "title": "Employee Handbook — Benefits Overview",
        "source": "handbook_benefits.pdf",
        "year": 2024,
        "quarter": "Q1",
        "department": "hr",
        "content": """
Benefits Overview — ACME Corporation Employee Handbook, Section 3.1

Health Insurance
ACME offers three health insurance plans through UnitedHealthcare: Standard PPO ($150/month employee contribution), Premium PPO ($250/month), and High-Deductible Health Plan with HSA ($75/month). Dental and vision coverage is included in all plans at no additional cost. Coverage begins on the first day of employment. Dependents can be added during open enrollment (November) or within 30 days of a qualifying life event.

Retirement Benefits
The company offers a 401(k) plan with immediate eligibility and a 50% employer match up to 6% of salary (effectively 3% match). Vesting is immediate for employee contributions and follows a 3-year cliff vesting schedule for employer matching. An after-tax Roth 401(k) option is also available. Financial planning consultations are available quarterly through Fidelity.

Paid Time Off
Employees receive PTO based on tenure: 0-2 years: 15 days, 3-5 years: 20 days, 6+ years: 25 days. PTO accrues per pay period and can be carried over up to 5 days into the next calendar year. Unused PTO beyond the carryover limit is forfeited. Additionally, ACME provides 10 paid holidays, 5 sick days, and 3 personal days annually.

Parental Leave
Primary caregivers receive 16 weeks of fully paid parental leave. Secondary caregivers receive 8 weeks of fully paid leave. Parental leave can be taken within 12 months of birth or adoption. Employees may request a gradual return-to-work schedule for up to 4 weeks following parental leave.

Professional Development
ACME provides an annual learning budget of $3,000 per employee for courses, certifications, conferences, and books. Tuition reimbursement is available for degree programs up to $10,000 per year, subject to manager approval and a minimum grade of B. Employees may take up to 5 days of paid study leave per year for exam preparation.
""",
    },
    {
        "title": "Product Spec — ACME Shield Security Platform",
        "source": "spec_shield.pdf",
        "year": 2024,
        "quarter": "Q3",
        "department": "product",
        "content": """
ACME Shield — Product Specification Document v2.1

Product Overview
ACME Shield is a zero-trust security platform designed for enterprise environments. The platform provides continuous identity verification, micro-segmentation, and real-time threat detection across hybrid cloud infrastructures. ACME Shield integrates with major identity providers (Okta, Azure AD, Google Workspace) and cloud platforms (AWS, Azure, GCP).

Core Features
Identity Verification: Continuous authentication using behavioral biometrics and device trust scoring. Users are re-verified based on risk signals rather than static session timeouts. Risk scores combine device health, location anomalies, and behavioral patterns.

Micro-Segmentation: Network traffic is segmented at the application layer using policy-as-code. Policies are defined in YAML and version-controlled. Changes are automatically tested against simulation environments before deployment. Lateral movement between segments requires explicit authorization.

Threat Detection: Real-time analysis of network flows, API calls, and user behavior using ML-based anomaly detection. The detection engine processes 50,000 events per second per node. Alert fatigue is reduced through automated correlation — related alerts are grouped into incidents with confidence scores.

Compliance and Certifications
ACME Shield has achieved: FedRAMP Moderate authorization, SOC 2 Type II compliance, ISO 27001 certification, and HIPAA readiness. The platform supports automated compliance reporting for PCI-DSS, GDPR, and CCPA requirements. Audit logs are tamper-proof and retained for 7 years.

Deployment Architecture
ACME Shield deploys as a Kubernetes operator in the customer's environment. The control plane runs in ACME's cloud; the data plane runs locally. No customer data leaves the customer's environment — only anonymized telemetry is sent to the control plane for ML model updates. Initial deployment takes approximately 4 hours with the guided setup wizard.
""",
    },
    {
        "title": "Engineering Wiki — Incident Management Runbook",
        "source": "wiki_incidents.pdf",
        "year": 2024,
        "quarter": "Q2",
        "department": "engineering",
        "content": """
Incident Management Runbook — Engineering Wiki

Severity Classification
P0 (Critical): Complete service outage affecting all users. Revenue impact > $100K/hour. Target response: 5 minutes. Target resolution: 1 hour.
P1 (Major): Significant degradation affecting >25% of users. Revenue impact > $10K/hour. Target response: 15 minutes. Target resolution: 4 hours.
P2 (Minor): Limited impact affecting <25% of users or non-critical functionality. Target response: 1 hour. Target resolution: 24 hours.
P3 (Low): Cosmetic issues, minor bugs, or improvement requests. Target resolution: 1 sprint.

On-Call Rotation
Each team maintains a primary and secondary on-call rotation using PagerDuty. On-call shifts are 1 week, Monday to Monday. The primary on-call must acknowledge pages within 5 minutes. If unacknowledged, the page escalates to the secondary on-call, then to the Engineering Manager. On-call engineers receive a $500/week stipend and compensatory time off.

Incident Communication
P0/P1 incidents require a dedicated Slack channel named #inc-YYYYMMDD-description. The Incident Commander (IC) posts status updates every 15 minutes for P0 and every 30 minutes for P1. Customer-facing incidents require coordination with the Customer Support team who manage external communications through StatusPage. The VP of Engineering is notified automatically for all P0 incidents.

War Room Protocol
P0 incidents automatically create a Zoom bridge. The IC assigns roles: IC (coordinates response), Tech Lead (drives investigation), Communications Lead (manages stakeholder updates), and Scribe (documents timeline). Decisions are made by the IC with input from the Tech Lead. Disagreements are escalated to the VP of Engineering.

Post-Mortem Process
All P0/P1 incidents require a written post-mortem within 48 hours. The post-mortem template includes: incident summary, timeline of events, impact assessment (users affected, duration, revenue impact), root cause analysis (using the 5 Whys method), contributing factors, action items with owners and deadlines, and lessons learned. Post-mortems are presented in the weekly engineering all-hands meeting.
""",
    },
]

ACME_DOCUMENTS = CORE_ACME_DOCUMENTS + DISTRACTOR_DOCUMENTS


# ---------------------------------------------------------------------------
# Dataset 2: Auth / API Operations Corpus (Class 7b - Advanced RAG)
# 10 focused technical documents used for BM25, Hybrid RRF, Reranking, & HyDE.
# ---------------------------------------------------------------------------

OPS_DOCUMENTS = [
    {
        "id": 1,
        "title": "Authentication System Overview",
        "content": (
            "The authentication system uses OAuth 2.0 with PKCE flow for all client applications. "
            "Tokens are issued with a 1-hour expiry and refresh tokens last 30 days. "
            "Multi-factor authentication is required for admin accounts. "
            "The auth service is deployed on Kubernetes with 3 replicas for high availability. "
            "Rate limiting is set to 100 requests per minute per IP."
        ),
    },
    {
        "id": 2,
        "title": "API Rate Limiting Policy",
        "content": (
            "All API endpoints enforce rate limiting based on the client subscription tier. "
            "Free tier: 60 requests/minute. Pro tier: 600 requests/minute. Enterprise: 6000 requests/minute. "
            "Rate limit headers (X-RateLimit-Remaining, X-RateLimit-Reset) are included in every response. "
            "When limits are exceeded, the API returns HTTP 429 with a Retry-After header."
        ),
    },
    {
        "id": 3,
        "title": "Error Handling Guide",
        "content": (
            "HTTP 400: Bad request. HTTP 401: Unauthorized, token may be expired, refresh it. "
            "HTTP 403: Forbidden, insufficient permissions. HTTP 404: Not found. "
            "HTTP 429: Rate limited, wait and retry with exponential backoff. "
            "HTTP 500: Server error, retry after 30 seconds, contact support if persistent."
        ),
    },
    {
        "id": 4,
        "title": "Deployment Runbook",
        "content": (
            "Production deployments happen daily at 2 AM UTC via automated CI/CD pipeline. "
            "Canary deployments are used with 5 percent traffic for 30 minutes before full rollout. "
            "Rollback procedure: run kubectl rollout undo in the production namespace. "
            "Health checks must pass for 5 consecutive minutes before traffic is shifted."
        ),
    },
    {
        "id": 5,
        "title": "Database Schema: Users Table",
        "content": (
            "The users table contains: id (UUID primary key), email (varchar unique indexed), "
            "password_hash (varchar), created_at (timestamp), last_login (timestamp), "
            "subscription_tier (enum: free, pro, enterprise), mfa_enabled (boolean default false), "
            "api_key_hash (varchar nullable). Soft deletes are used via a deleted_at column."
        ),
    },
    {
        "id": 6,
        "title": "Incident Response: Auth Service Outage Jan 2024",
        "content": (
            "On January 12 2024 the authentication service experienced a 47-minute outage due to "
            "database connection pool exhaustion. Root cause: a deployment introduced a query that "
            "held connections for 30+ seconds under load. Impact: approximately 12000 users unable "
            "to log in. Resolution: deployment rolled back and query optimized."
        ),
    },
    {
        "id": 7,
        "title": "API Versioning Strategy",
        "content": (
            "The API uses URL-based versioning (e.g. /v1/ and /v2/). Breaking changes require a new "
            "major version. Non-breaking additions are added to the current version. Deprecated endpoints "
            "return a Sunset header with the removal date. Version v1 will be sunset on June 30 2025. "
            "All clients must migrate to v2 by that date."
        ),
    },
    {
        "id": 8,
        "title": "Monitoring and Alerting Setup",
        "content": (
            "We use Prometheus for metrics collection and Grafana for dashboards. Critical alerts: "
            "p99 latency above 500ms, error rate above 1 percent, pod restarts above 3 in 5 minutes. "
            "Warning alerts: p95 latency above 200ms, CPU usage above 80 percent sustained for 10 minutes. "
            "Alerts route to PagerDuty for critical and Slack for warnings."
        ),
    },
    {
        "id": 9,
        "title": "Security: Token Refresh Flow",
        "content": (
            "When an access token expires the client sends the refresh token to POST /auth/refresh. "
            "The server validates the refresh token, checks it has not been revoked, and issues a new "
            "access token plus new refresh token (rotation). The old refresh token is immediately invalidated. "
            "If a revoked refresh token is used ALL tokens for that user are invalidated."
        ),
    },
    {
        "id": 10,
        "title": "Onboarding: New Developer Setup",
        "content": (
            "Step 1: Clone the monorepo from GitHub. Step 2: Run make setup to install dependencies. "
            "Step 3: Copy .env.example to .env and fill in local database credentials. "
            "Step 4: Run make migrate for database schema. Step 5: Run make seed for test data. "
            "Step 6: Run make dev to start the server on localhost:3000."
        ),
    },
]


# ---------------------------------------------------------------------------
# Dataset 3: Multi-Hop Context Rot Experiment (Class 7b - Part 1)
# ---------------------------------------------------------------------------

CONTEXT_ROT_FACT_A = (
    "Dr. Elena Vasquez was appointed as the lead researcher for the classified "
    "AURORA-7 initiative after her successful tenure directing the Meridian program."
)

CONTEXT_ROT_FACT_B = (
    "In a private briefing last Tuesday, Dr. Vasquez confirmed that the launch window "
    "for her current project opens on March 15, 2024, pending final safety reviews."
)

CONTEXT_ROT_QUESTION = "What is the launch date for AURORA-7?"

FILLER_POOL = [
    "The quarterly infrastructure review highlighted upgrades to the east-coast data centers. Migration timelines were set for late Q2. The operations team reported a 99.97 percent uptime for the previous period and proposed additional redundancy measures for the backup systems.",
    "Dr. James Morton presented findings from the computational biology lab. The new protein folding algorithm showed a 34 percent improvement in prediction accuracy. Funding proposals were submitted to three federal agencies for continued research.",
    "Project TITAN-6 entered Phase 3 clinical evaluation under the supervision of Dr. Sarah Lin. Preliminary results are expected by August 2024. The regulatory affairs team has begun preparing submission documents for the oversight board.",
    "The advanced materials team tested a new ceramic composite for thermal shielding. Results exceeded expectations at temperatures above 2000 degrees Celsius. A patent application was filed and manufacturing partners have been contacted.",
    "Chief Financial Officer Mark Reynolds presented the revised budget allocations for fiscal year 2025. Research and development spending will increase by 18 percent. Capital expenditure for new laboratory facilities was approved at 47 million dollars.",
    "The cybersecurity division completed its annual red team exercise across all classified networks. Two medium-severity vulnerabilities were discovered and patched within 72 hours. New endpoint detection protocols were deployed organization-wide.",
    "Professor Lisa Chang published her team's findings on quantum entanglement stability in the latest issue of Physical Review Letters. The results suggest a viable path toward error-corrected quantum computing within the next decade.",
    "Project ORION-11 received continued funding approval from the defense advisory panel. The next milestone review is scheduled for May 2024. Program manager David Kowalski noted that the project remains on schedule and within budget parameters.",
    "The talent acquisition team reported hiring 43 new researchers across six departments. Retention rates improved to 94 percent following the introduction of flexible work arrangements. The mentorship program expanded to include 120 pairs.",
    "Environmental monitoring stations detected a slight increase in seismic activity near the northern test facility. Geological surveys confirmed no structural risk. Additional monitoring equipment has been installed as a precautionary measure.",
    "The satellite communications upgrade was completed two weeks ahead of schedule. Bandwidth capacity doubled to support the growing number of field operations. Dr. Robert Kim oversaw the final integration testing phase and signed off on deployment.",
    "Project NEBULA-4 concluded its preliminary design review. The propulsion subsystem exceeded thrust-to-weight requirements by 12 percent. Systems engineering lead Patricia Gomez recommended advancing to the detailed design phase in Q3.",
    "The medical research wing reported promising results from the Phase 2 trial of compound MRX-7821. Efficacy rates reached 67 percent in the target population. An expanded trial involving 2000 additional participants was approved for the next quarter.",
    "Facilities management completed the renovation of Building 7, adding 15000 square feet of laboratory space. The new cleanroom meets ISO Class 5 standards. Occupancy is planned for early February 2024.",
    "Dr. Amanda Foster's team demonstrated a novel machine learning approach for anomaly detection in network traffic. The system reduced false positive rates by 40 percent compared to existing methods used across the organization.",
    "The supply chain optimization initiative yielded a 22 percent reduction in procurement lead times. Strategic partnerships with three new vendors were established. Inventory carrying costs decreased by 1.3 million dollars annually.",
    "The HELIOS-8 solar energy research program completed its first full year of field testing. Energy conversion efficiency averaged 31.4 percent across all test sites. Results will be presented at the International Energy Conference in Geneva.",
    "Human resources launched the updated professional development framework. Over 300 employees enrolled in the advanced leadership track. The tuition reimbursement budget was increased by 25 percent to accommodate growing demand.",
    "The autonomous systems laboratory tested its latest navigation algorithm in simulated urban environments. The system achieved a 98.7 percent obstacle avoidance rate. Real-world field trials are planned for the second half of 2024.",
    "Project AEGIS-3 was formally closed after achieving all deliverables ahead of schedule. The final report documented 14 technical innovations and 6 patent filings. Lessons learned sessions were conducted with all participating teams.",
]

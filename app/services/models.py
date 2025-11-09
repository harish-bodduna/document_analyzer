from sentence_transformers import SentenceTransformer
from transformers import pipeline
import torch


class EmbeddingModelsPipeline:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").to(self.device)
        self.summarizer = pipeline(
            "summarization", model="facebook/bart-large-cnn", device=self.device
        )
        # self.query_rewriter = pipeline("text2text-generation", model="facebook/bart-base", device=self.device)
        # self.scorer = pipeline("text-classification", model="distilbert-base-uncased", device=self.device)
        # self.query_rewriter = pipeline("text2text-generation", model="facebook/bart-large-cnn", device=self.device) #
        # self.scorer = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english", device=self.device)
        self.dates_first_queries = [
            "What is the Proposal Submission Deadline?",
            "What is the due date to submit proposal?",
            "What are the timelines mentioned?",
            "List all deadlines and timelines in the RFP Request for Proposal",
            "What are the important dates mentioned in the document?",
            "What is the submission deadline date timeline?",
            "Responses Due Timeline",
            "What is the date time action for proposal RFI or RFP?",
        ]
        self.variable = "January, February, March, April, May, June, July, August, September, October, November, December"
        self.dates_second_queries = [
            "What are the various timelines mentioned",
            "Proposal Submission Deadline, Due date, Timeline, Submission of proposals by",
            f"Proposals Due {self.variable}",
            f"send responses by {self.variable}",
            f"Responses due by {self.variable}",
            f"Due date {self.variable}",
            f"Request for Proposal (RFQ) {self.variable}",
            f"no later than {self.variable}",
            f"must be received by {self.variable}",
            f"must be submitted before S{self.variable}"
        ]
        self.requirement_first_queries = [
            "Extract any security requirements specified in the document.",
            "What are the main requirements specified in this RFP?",
            "List the technical requirements mentioned in the document.",
            "What are the functional requirements outlined in this RFP?",
            "What are the vendor qualification requirements mentioned?",
            "Identify any key project goals and success criteria.",
            "What is the overall scope of work outlined in the document?",
            "What are the reporting or documentation requirements specified?",
            "What are the compliance or regulatory requirements mentioned?",
            "What are the quality assurance or testing requirements stated in the RFP?",
            "Extract any user experience or interface requirements from the RFP.",
            "What are the maintenance and support requirements outlined?",
            "List the technology or platform specifications required.",
            "What software/hardware standards must be met?",
            "What are the functional requirements described in this RFP?",
            "Identify any features or functionalities that need to be included.",
            "Describe any infrastructure requirements specified.",
            "Describe the expected outcomes or deliverables.",
            "List any industry standards or certifications required.",
            "List any requirements related to payment terms or pricing models.",
            "What qualifications or experience are required for vendors?",
            "List any specific requirements for vendor references or previous project examples.",
            "Describe any compatibility expectations or dependencies.",
            "What are the documentation or reporting requirements?",
            "List any specific design elements or user experience features.",
            "What are the maintenance and support expectations?",
            "Identify any requirements for post-delivery support or training."
        ]
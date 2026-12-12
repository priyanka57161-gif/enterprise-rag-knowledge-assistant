from pathlib import Path
from rdflib import Graph


ONTOLOGY_PATH = "ontology/enterprise_ontology.ttl"


def load_ontology(file_path=ONTOLOGY_PATH):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Ontology file not found: {file_path}"
        )

    graph = Graph()
    graph.parse(str(path), format="turtle")

    return graph


def get_employees(graph):
    query = """
    PREFIX ex: <http://example.org/enterprise#>

    SELECT ?employee ?name
    WHERE {
        ?employee a ex:Employee .
        ?employee ex:employeeName ?name .
    }
    """

    return list(graph.query(query))


def get_failed_transactions(graph):
    query = """
    PREFIX ex: <http://example.org/enterprise#>

    SELECT ?transaction ?status
    WHERE {
        ?transaction a ex:PaymentTransaction .
        ?transaction ex:transactionStatus ?status .
        FILTER(CONTAINS(LCASE(STR(?status)), "failed"))
    }
    """

    return list(graph.query(query))


def get_support_tickets(graph):
    query = """
    PREFIX ex: <http://example.org/enterprise#>

    SELECT ?ticket ?status
    WHERE {
        ?ticket a ex:SupportTicket .
        ?ticket ex:ticketStatus ?status .
    }
    """

    return list(graph.query(query))


def get_restricted_documents(graph):
    query = """
    PREFIX ex: <http://example.org/enterprise#>

    SELECT ?document ?access
    WHERE {
        ?document a ex:EnterpriseDocument .
        ?document ex:documentAccess ?access .
    }
    """

    return list(graph.query(query))


if __name__ == "__main__":
    ontology = load_ontology()

    print("Enterprise Ontology Loaded Successfully")
    print("Total RDF triples:", len(ontology))

    print("\nEmployees:")
    for employee, name in get_employees(ontology):
        print(employee, "-", name)

    print("\nFailed Transactions:")
    for transaction, status in get_failed_transactions(ontology):
        print(transaction, "-", status)

    print("\nSupport Tickets:")
    for ticket, status in get_support_tickets(ontology):
        print(ticket, "-", status)

    print("\nEnterprise Documents:")
    for document, access in get_restricted_documents(ontology):
        print(document, "-", access)
      

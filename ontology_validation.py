from pathlib import Path

from rdflib import Graph, Namespace, RDF, RDFS
from rdflib.namespace import OWL
from owlrl import DeductiveClosure, OWLRL_Semantics
from pyshacl import validate


BASE_DIR = Path(__file__).resolve().parent

ONTOLOGY_PATH = BASE_DIR / "ontology" / "enterprise_ontology.ttl"
SHAPES_PATH = BASE_DIR / "ontology" / "enterprise_shapes.ttl"

EX = Namespace("http://example.org/enterprise#")


def load_ontology(file_path=ONTOLOGY_PATH):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Ontology file not found: {path}"
        )

    graph = Graph()
    graph.parse(str(path), format="turtle")

    return graph


def validate_ontology(graph):
    errors = []

    required_classes = [
        EX.Employee,
        EX.Onboarding,
        EX.PaymentTransaction,
        EX.SupportTicket,
        EX.SecurityPolicy,
        EX.EnterpriseDocument,
    ]

    for class_uri in required_classes:
        is_owl_class = (
            class_uri,
            RDF.type,
            OWL.Class
        ) in graph

        is_rdfs_class = (
            class_uri,
            RDF.type,
            RDFS.Class
        ) in graph

        if not (is_owl_class or is_rdfs_class):
            errors.append(
                f"Missing class declaration: {class_uri}"
            )

    return errors


def run_owl_reasoning(graph):
    inferred_graph = Graph()

    for triple in graph:
        inferred_graph.add(triple)

    DeductiveClosure(
        OWLRL_Semantics
    ).expand(inferred_graph)

    return inferred_graph


def validate_shacl(data_graph, shapes_path=SHAPES_PATH):
    path = Path(shapes_path)

    if not path.exists():
        raise FileNotFoundError(
            f"SHACL shapes file not found: {path}"
        )

    shapes_graph = Graph()
    shapes_graph.parse(
        str(path),
        format="turtle"
    )

    conforms, report_graph, report_text = validate(
        data_graph,
        shacl_graph=shapes_graph,
        inference="rdfs",
        abort_on_first=False,
        allow_infos=False,
        allow_warnings=False,
    )

    return conforms, report_graph, report_text


def main():
    print("Loading enterprise ontology...")

    graph = load_ontology()

    print("Ontology loaded successfully.")
    print("Original RDF triples:", len(graph))

    print("\nRunning ontology structural validation...")

    errors = validate_ontology(graph)

    if errors:
        print("Ontology validation failed:")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("Ontology structural validation passed.")

    print("\nRunning OWL-RL reasoning...")

    inferred_graph = run_owl_reasoning(graph)

    print("OWL-RL reasoning completed.")
    print("Inferred RDF triples:", len(inferred_graph))
    print(
        "New inferred triples:",
        len(inferred_graph) - len(graph)
    )

    print("\nRunning SHACL validation...")

    conforms, report_graph, report_text = validate_shacl(
        graph
    )

    print(report_text)

    if not conforms:
        print("SHACL validation failed.")
        raise SystemExit(1)

    print("SHACL validation passed.")
    print("\nAll ontology checks completed successfully!")


if __name__ == "__main__":
    main()
    

# app/routes/search.py
import os
import random
import logging

from flask import Blueprint, request, jsonify, current_app, url_for, send_from_directory, abort

from app.stallings import (
    StallingsGraph,
    make_color_map,
    draw_stallings_graph,
)

logger = logging.getLogger("stallings_app")

search_bp = Blueprint("search", __name__)

@search_bp.route("/images/<session>/<filename>")
def serve_image(session, filename):
    images_root = current_app.config["IMAGES_ROOT"]
    session_dir = os.path.join(images_root, session)

    if not os.path.exists(os.path.join(session_dir, filename)):
        abort(404)

    return send_from_directory(session_dir, filename)

@search_bp.route("/search", methods=["POST"])
def search():
    """
    Endpoint called by the frontend to perform Stallings folding.

    Expects JSON:
        {
            "free_generators": ["a", "b", ...],
            "subgroup_generators": ["abA", "Ba", ...],
            "element_to_test": "abbAAbaaaB" or null
        }

    Returns JSON:
        {
            "rank": "...",
            "index": "...",
            "generators": "...",
            "normal": "...",
            "element_word": "...",                  # only if provided
            "element_in_subgroup": true/false,      # only if provided
            "element_decomposition": [... or null]  # only if provided
        }
    """
    try:
        data = request.get_json(force=True, silent=False)
    except Exception as e:
        logger.exception("Failed to parse JSON body")
        return jsonify({"error": "Invalid JSON body"}), 400

    if data is None:
        logger.error("No JSON received at /search")
        return jsonify({"error": "No JSON body provided"}), 400

    free_generators_raw = data.get("free_generators", [])
    subgroup_generators_raw = data.get("subgroup_generators", [])
    element_to_test_raw = data.get("element_to_test", None)

    logger.info(
        "Received /search request with free_generators=%s, subgroup_generators=%s, element_to_test=%r",
        free_generators_raw,
        subgroup_generators_raw,
        element_to_test_raw,
    )

    # ------------------------------------------------------------------
    # 1. Basic validation and cleaning of inputs
    # ------------------------------------------------------------------
    if not isinstance(free_generators_raw, list) or len(free_generators_raw) == 0:
        msg = "free_generators must be a non-empty list"
        logger.error(msg)
        return jsonify({"error": msg}), 400

    if not isinstance(subgroup_generators_raw, list) or len(subgroup_generators_raw) == 0:
        msg = "subgroup_generators must be a non-empty list"
        logger.error(msg)
        return jsonify({"error": msg}), 400

    # Normalize free generators: strip spaces, keep only non-empty
    free_generators = []
    for g in free_generators_raw:
        if not isinstance(g, str):
            continue
        g_clean = g.strip()
        if not g_clean:
            continue
        free_generators.append(g_clean)

    # Normalize subgroup generators: strip spaces
    subgroup_generators = []
    for w in subgroup_generators_raw:
        if not isinstance(w, str):
            continue
        w_clean = w.strip()
        if not w_clean:
            continue
        subgroup_generators.append(w_clean)

    if not free_generators:
        msg = "After cleaning, no valid free group generators remain."
        logger.error(msg)
        return jsonify({"error": msg}), 400

    if not subgroup_generators:
        msg = "After cleaning, no valid subgroup generators remain."
        logger.error(msg)
        return jsonify({"error": msg}), 400

    logger.info(
        "Cleaned free_generators=%s, subgroup_generators=%s",
        free_generators,
        subgroup_generators,
    )

    # ------------------------------------------------------------------
    # 1a. Normalize and validate element_to_test (optional)
    # ------------------------------------------------------------------
    element_word = None
    if element_to_test_raw is not None:
        if not isinstance(element_to_test_raw, str):
            msg = "element_to_test must be a string or null."
            logger.error(msg)
            return jsonify({"error": msg}), 400

        element_word = element_to_test_raw.strip()
        if element_word == "":
            # Treat empty string as "no element to test"
            element_word = None

    # If we have an element to test, verify that all letters come from the free generators
    allowed_letters = {g.lower() for g in free_generators}
    if element_word is not None:
        for ch in element_word:
            # We interpret the word as a sequence of letters; spaces are invalid
            if ch.isspace():
                msg = "element_to_test must not contain whitespace."
                logger.error(msg)
                return jsonify({"error": msg}), 400
            if ch.lower() not in allowed_letters:
                msg = (
                    f"Element to test contains letter '{ch}' which is not a "
                    f"free generator or its inverse."
                )
                logger.error(msg)
                return jsonify({"error": msg}), 400

    # ------------------------------------------------------------------
    # 2. Run Stallings Folding
    # ------------------------------------------------------------------
    try:
        sg = StallingsGraph(free_generators)
        sg.add_subgroup_generators(subgroup_generators)

        logger.info("Initial graph constructed; starting full folding with drawings.")

        # Prepare colour map and destination directory for PNGs
        color_map = make_color_map(free_generators)
        fold_images = []

        # Folder under your static dir
        images_root = current_app.config["IMAGES_ROOT"]
        num = random.randint(1, 100000)

        session_folder = f"foldings_{num}"
        foldings_dir = os.path.join(images_root, session_folder)
        os.makedirs(foldings_dir, exist_ok=True)

        def draw_cb(graph, stage):
            # draw graph, save into data/images/foldings, and remember URL
            path = draw_stallings_graph(
                graph,
                stage,
                color_map,
                save_dir=foldings_dir,
                show_in_notebook=False,  # no need for Colab display here
            )
            filename = os.path.basename(path)
            url = url_for("search.serve_image", session=session_folder, filename=filename)
            fold_images.append(url)
            logger.info("Saved folding stage %s to %s (url=%s)", stage, path, url)

        sg.fully_fold(draw_callback=draw_cb)  # <-- now we draw each stage

        # rank
        rank_val = sg.subgroup_rank()
        logger.info("Subgroup rank computed: %s", rank_val)

        # index
        idx_val = sg.subgroup_index()
        index_str = "infinite" if idx_val == float("inf") else str(idx_val)
        logger.info("Subgroup index computed: %s", index_str)

        # normality
        is_normal = sg.is_normal_subgroup()
        normal_str = "yes" if is_normal else "no"
        logger.info("Subgroup normality: %s", normal_str)

        # final free generating set of H
        final_gens = sg.final_subgroup_generators()
        gens_str = "⟨" + ", ".join(final_gens) + "⟩" if final_gens else "⟨ ⟩"
        logger.info("Final free generating set of H: %s", gens_str)

    except ValueError as ve:
        # e.g. invalid letters not in the free generators
        logger.exception("ValueError during Stallings processing: %s", ve)
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        logger.exception("Unexpected error during Stallings processing: %s", e)
        return jsonify({"error": "Internal server error"}), 500

    # ------------------------------------------------------------------
    # 3. Optional: membership + decomposition for element_to_test
    # ------------------------------------------------------------------
    element_in_subgroup = None
    element_decomposition = None

    if element_word is not None:
        try:
            # contains_element returns (bool, basis_words, decomp_words)
            is_member, basis_words, decomp_words = sg.contains_element(
                element_word,
                return_decomposition=True,
                return_path=False,
            )
            element_in_subgroup = bool(is_member)
            element_decomposition = decomp_words  # None if not in subgroup

            logger.info(
                "Membership test for %r: in_subgroup=%s, decomposition=%s",
                element_word,
                element_in_subgroup,
                element_decomposition,
            )
        except ValueError as ve:
            # Should not happen if our earlier validation is correct, but guard anyway
            logger.exception(
                "ValueError during membership test for %r: %s",
                element_word,
                ve,
            )
            return jsonify({"error": str(ve)}), 400
        except Exception as e:
            logger.exception(
                "Unexpected error during membership test for %r: %s",
                element_word,
                e,
            )
            return jsonify({"error": "Internal server error"}), 500

    # ------------------------------------------------------------------
    # 4. Return results as strings (+ membership info if requested)
    # ------------------------------------------------------------------
    response = {
        "rank": str(rank_val),
        "index": index_str,
        "generators": gens_str,
        "normal": normal_str,
        # NEW: URLs of all folding stages in order
        "folding_images": fold_images,
    }

    if element_word is not None:
        response["element_word"] = element_word
        response["element_in_subgroup"] = element_in_subgroup
        response["element_decomposition"] = element_decomposition

    logger.info("Returning response: %s", response)
    return jsonify(response), 200

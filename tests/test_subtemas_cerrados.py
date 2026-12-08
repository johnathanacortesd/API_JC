"""Tests de la lista cerrada de subtemas (pestaña Excel Personalizado)."""
import unittest

import subtemas_cerrados as subc


class ListaSubtemasTest(unittest.TestCase):
    def test_lista_por_defecto(self):
        cats = subc.parse_lista_subtemas(subc.SUBTEMAS_POR_DEFECTO)
        self.assertEqual(len(cats), 23)
        self.assertEqual(sum(c.seccion == "Categorías específicas" for c in cats), 5)
        self.assertEqual(subc.categoria_respaldo(cats), "Vida universitaria")

    def test_formato_libre_y_duplicados(self):
        cats = subc.parse_lista_subtemas("- Deportes: fútbol\n1. Salud\nDEPORTES: repetido\n\nOtros:\n* Varios")
        self.assertEqual([c.nombre for c in cats], ["Deportes", "Salud", "Varios"])
        self.assertEqual(cats[2].seccion, "Otros")
        self.assertEqual(subc.categoria_respaldo(cats), subc.SIN_CLASIFICAR)

    def test_interpretar_respuesta(self):
        cats = subc.parse_lista_subtemas("• Deportes\n• Cultura y patrimonio")
        self.assertEqual(subc.interpretar_respuesta({"id": 2}, cats).nombre, "Cultura y patrimonio")
        self.assertEqual(subc.interpretar_respuesta({"categoria": "cultura y PATRIMONIO"}, cats).nombre,
                         "Cultura y patrimonio")
        self.assertIsNone(subc.interpretar_respuesta({"id": 9}, cats))
        self.assertIsNone(subc.interpretar_respuesta({"categoria": "Inventada"}, cats))
        self.assertIsNone(subc.interpretar_respuesta(None, cats))

    def test_texto_de_columnas(self):
        fila = {"A": "uno", "B": float("nan"), "C": "tres"}
        self.assertEqual(subc.texto_de_columnas(fila, ["A"]), "uno")
        self.assertEqual(subc.texto_de_columnas(fila, ["A", "B", "C"]), "A: uno\nC: tres")

    def test_armonizar_y_deduplicar(self):
        self.assertEqual(subc.armonizar_por_grupo(["a", "b", "b", "c"], [1, 1, 1, 2]), ["b", "b", "b", "c"])
        unicos, mapa = subc.deduplicar_textos(["Hola!", "hola", "Otro"])
        self.assertEqual((len(unicos), mapa), (2, [0, 0, 1]))


if __name__ == "__main__":
    unittest.main()

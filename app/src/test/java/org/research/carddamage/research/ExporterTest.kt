package org.research.carddamage.research

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

class ExporterTest {

    @Test
    fun testCsvEscaping() {
        assertEquals("simple", CsvUtils.escape("simple"))
        assertEquals("\"with,comma\"", CsvUtils.escape("with,comma"))
        assertEquals("\"with\"\"quote\"", CsvUtils.escape("with\"quote"))
        assertEquals("\"with\nnewline\"", CsvUtils.escape("with\nnewline"))
        assertEquals("\"with,comma\"\"and quote\"", CsvUtils.escape("with,comma\"and quote"))
    }

    @Test
    fun testDecimalFormattingAlwaysUsesDot() {
        // Test regardless of default JVM locale
        val originalLocale = Locale.getDefault()
        try {
            Locale.setDefault(Locale.GERMANY) // uses comma for decimal in normal formatting
            val f = 12.3456f
            val formattedF = CsvUtils.formatFloat(f, 4)
            assertEquals("12.3456", formattedF)
            assertFalse(formattedF.contains(","))
            assertTrue(formattedF.contains("."))

            val d = 987.654321
            val formattedD = CsvUtils.formatDouble(d, 4)
            assertEquals("987.6543", formattedD)
            assertFalse(formattedD.contains(","))
            assertTrue(formattedD.contains("."))
        } finally {
            Locale.setDefault(originalLocale)
        }
    }

    @Test
    fun testStageSummaryStatsMath() {
        val data = doubleArrayOf(10.0, 20.0, 30.0, 40.0, 50.0)
        val s = StageSummary.compute(data)
        assertEquals(30.0, s.mean, 1e-4)
        assertEquals(10.0, s.min, 1e-4)
        assertEquals(50.0, s.max, 1e-4)
        assertEquals(30.0, s.median, 1e-4)
        // 95th percentile of 5 items is item at index floor(4 * 0.95) = 3 -> 40.0 or 50.0
        assertTrue(s.p95 in 40.0..50.0)
    }
}

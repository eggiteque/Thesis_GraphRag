<template>
  <q-layout view="lHh Lpr lFf">
    <GraphBg class="graphbg" />

    <q-header class="bg-transparent">
      <q-toolbar>
        <q-btn dense color="black" flat round icon="menu" @click="leftDrawerOpen = !leftDrawerOpen" />
      </q-toolbar>
    </q-header>

    <q-drawer v-model="leftDrawerOpen" bordered>
      <q-list>
        <q-item>
          <q-item-section>
            <q-file
              v-model="pdfFile"
              label="Datei hochladen"
              dense
              multiple
              @update:model-value="handleUpload"
            />
          </q-item-section>
        </q-item>

        <q-separator />

        <q-item-label header class="text-weight-bold q-mt-sm">Hochgeladene PDFs</q-item-label>
        <div style="overflow-y: auto; max-height: 80vh">
          <q-item
            v-for="file in pdfStore.uploadedPdfs"
            :key="file.name"
            clickable
            class="q-pb-xs"
          >
            <q-item-section avatar>
              <q-icon
                v-if="file.embedded"
                name="check_circle"
                color="green"
                size="md"
                class="q-mr-sm"
              />
              <q-spinner
                v-else
                color="grey"
                size="sm"
                class="q-mr-sm"
              />
            </q-item-section>

            <q-item-section @click="openPdf(file.name)">
              {{ file.name }}

            </q-item-section>

            <q-item-section side>
              <q-btn
                icon="delete"
                flat
                dense
                color="negative"
                @click.stop="handleDelete(file.name)"
              />
            </q-item-section>
          </q-item>
        </div>

        <div class="q-pa-md q-mb-none absolute-bottom">
          <q-separator class="q-mb-md" />
          <q-btn-toggle
            v-model="selectedLanguage"
            toggle-color="deep-purple-9"
            :options="[ { label: 'de', value: 'german' }, { label: 'en', value: 'english' } ]"
            spread
            unelevated
          />
        </div>
      </q-list>
    </q-drawer>

    <q-page-container>
      <router-view />
    </q-page-container>

    <q-dialog v-model="showPdf" persistent full-width full-height>
      <q-card class="bg-white" style="max-height: 100vh; overflow: hidden;">
        <q-bar>
          <div class="text-h6">PDF Vorschau</div>
          <q-space />
          <q-btn icon="close" flat round dense @click="showPdf = false" />
        </q-bar>
        <iframe :src="pdfUrl" style="border: none; width: 100%; height: calc(100vh - 50px);" />
      </q-card>
    </q-dialog>
  </q-layout>
</template>

<script>
import { Notify } from 'quasar'
import GraphBg from 'components/GraphBg.vue'
import { api } from 'boot/axios'
import { usePdfStore } from 'stores/pdfStore'
import { useSettingsStore } from 'stores/settingsStore'

export default {
  components: { GraphBg },

  data() {
    return {
      pdfFile: null,
      pdfUrl: null,
      showPdf: false,
      leftDrawerOpen: true,
      uploading: false,
      settings: useSettingsStore()
    }
  },

  computed: {
    pdfStore() {
      return usePdfStore()
    },
    selectedLanguage: {
      get() {
        return this.settings.selectedLanguage
      },
      set(value) {
        this.settings.selectedLanguage = value
      }
    }
  },

  async mounted() {
    await this.pdfStore.fetchUploadedPdfs()
  },

  methods: {
    async handleUpload(files) {
      if (!files || files.length === 0) return
      this.uploading = true

      for (const file of files) {
        let existing = this.pdfStore.getPdfByName(file.name)
        if (!existing) {
          this.pdfStore.uploadedPdfs.push({
            name: file.name,
            status: 'processing',
            progress: 0,
            embedded: false
          })
        }else {
          existing.status = 'processing'
        }

        await this.uploadAndIngest(file)
      }

      this.uploading = false
    },

    async uploadAndIngest(file) {
      const entry = this.pdfStore.getPdfByName(file.name)

      const formData = new FormData()
      formData.append("file", file)
      try {
        await api.post('/verification/upload', formData)
      } catch (err) {
        entry.status = "error"
        Notify.create({ type: 'negative', message: `Upload fehlgeschlagen: ${file.name}` })
        return
      }

      const streamUrl = `${api.defaults.baseURL}/verification/stream-ingestion?filename=${encodeURIComponent(file.name)}`
      const eventSource = new EventSource(streamUrl)

      eventSource.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data)

          const index = this.pdfStore.uploadedPdfs.findIndex(f => f.name === file.name)
          if (index === -1) return

          const current = this.pdfStore.uploadedPdfs[index]
          const updated = { ...current }

          if (payload.status === "chunk_ingested" && updated.status !== 'error') {
            updated.embedded = true
          }

          if (payload.status === "complete") {
            updated.status = "embedded"
            eventSource.close()
          }

          if (payload.status === "error") {
            updated.status = "error"
            Notify.create({ type: 'negative', message: `Ingestion fehlgeschlagen: ${file.name}` })
            eventSource.close()
          }

          if (payload.status === "timeout") {
            console.warn('SSE timeout occurred — no update to status.')
            eventSource.close()
          }

          this.pdfStore.uploadedPdfs.splice(index, 1, updated)

        } catch (err) {
          console.error("Stream parse error:", err)
        }
      }


      eventSource.onerror = (err) => {
        console.error("SSE error:", err)
        entry.status = 'error'
        Notify.create({ type: 'negative', message: `Ingestion-Verbindung fehlgeschlagen: ${file.name}` })
        eventSource.close()
      }
    },

    async openPdf(filename) {
      try {
        const response = await api.get(`/verification/pdf/${filename}`, { responseType: 'blob' })
        const blob = response.data
        this.pdfUrl = URL.createObjectURL(blob)
        this.showPdf = true
      } catch (err) {
        console.error("Fehler beim Laden des PDFs:", err)
        Notify.create({ type: 'negative', message: 'PDF konnte nicht geladen werden.' })
      }
    },

    async handleDelete(filename) {
      const confirmed = confirm(`Möchten Sie die Datei "${filename}" wirklich löschen?`)
      if (!confirmed) return

      try {
        await this.pdfStore.deletePdf(filename)
        Notify.create({ type: 'positive', message: `PDF "${filename}" wurde gelöscht.` })
      } catch (err) {
        Notify.create({ type: 'negative', message: 'Löschen fehlgeschlagen.' })
      }
    }
  }
}
</script>

<style scoped>
.graphbg {
  position: absolute;
  width: 100%;
}
</style>

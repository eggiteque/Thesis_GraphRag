<template>
  <q-page class="q-pa-xl flex flex-center">
    <q-card class="q-pa-xl q-pt-xl shadow-2" style="width: 100%; max-width: 1500px; z-index:2000">
      <!-- Banner -->
      <div class="relative-position q-mb-xl">
        <div class="absolute-top text-center shadow-2" style="transform: translateY(-110%) rotate(-3deg); z-index: 2;">
          <q-card flat class="bg-white text-primary q-pa-sm">
            <div class="text-black text-h4 text-center">Frag deine Vorschrift</div>
            <div class="primary-bg text-white q-mt-sm q-pa-sm text-h6">
              Verlässlich. Verständlich. Verifiziert.
            </div>
          </q-card>
        </div>
      </div>

      <!-- Carousel -->
      <div style="margin-bottom: 40px; width: 100%; display: flex; justify-content: center;">
        <carousel-3d
          :autoplay="true"
          :autoplay-timeout="3000"
          :display="17"
          :controls-visible="false"
          :space="150"
          :border="1"
          :width="148"
          :height="210"
          :key="carouselKey"
        >
          <slide v-for="(src, index) in pdfStore.pdfPreviews" :key="index" :index="index">
            <img :src="src" alt="PDF Preview" style="object-fit: contain; border-radius: 6px;" />
          </slide>
        </carousel-3d>
      </div>

      <!-- Input -->
      <div class="row no-wrap items-stretch q-mb-md">
        <div class="col">
          <q-input
            v-model="question"
            @keydown.enter="submitQuestion()"
            label="Was möchtest du wissen?"
            filled
            standout
            dense
            color="indigo-7"
          />
        </div>
        <div class="row">
          <q-btn
            label="FRAGE STELLEN"
            class="primary-bg text-white q-ml-sm"
            @click="submitQuestion"
            unelevated
            no-caps
            style="min-height: 40px;"
            :loading="loading"
          />
          <q-btn
            label="Abbrechen"
            class="q-ml-sm"
            color="negative"
            @click="cancelStream"
            v-if="loading"
          />
        </div>
      </div>

      <!-- Tab Selector -->
      <q-card-section class="q-mb-md flex justify-center">
        <div class="q-gutter-sm">
          <q-btn
            v-for="(answer, index) in answers"
            :key="'tab-' + index"
            outline
            color="primary"
            @click="selectTab(index)"
            :class="{ 'bg-grey-3 text-primary': currentTab === index }"
            no-caps
            size="sm"
          >
            <span>Antwort {{ index + 1 }}</span>
            <q-badge v-if="unseenTabs.has(index)" color="red" class="q-ml-xs">!</q-badge>
          </q-btn>
        </div>
      </q-card-section>

      <!-- Results -->
      <div v-if="showResults">
      <!-- Answer Section -->
      <q-card flat bordered class="bg-grey-2 q-pa-md q-mb-md">
        <q-item>
          <q-item-section avatar>
            <q-spinner v-if="!answers[currentTab]" name="result_spinner" />
            <q-icon v-else name="quiz" />
          </q-item-section>

          <q-item-section>
            <div class="row items-center justify-between full-width">
              <div class="text-subtitle1">Antwort</div>
              <q-btn
                label="Details anzeigen"
                icon="info"
                color="black"
                flat
                dense
                @click="showDetails = true"
              />
            </div>
          </q-item-section>
        </q-item>


        <div v-if="answers[currentTab]" style="max-height: 300px; overflow-y: auto;">
          {{ answers[currentTab] }}
        </div>
        <div v-else>Keine Antwort vorhanden.</div>
      </q-card>
      <div class="row justify-end q-mt-md">
        <q-btn
          label="Verlauf löschen"
          color="warning"
          @click="clearChat"
        />
      </div>


          <q-dialog v-model="showDetails" position="right">
            <q-card style="width: 500px; max-height: 100vh;" class="q-pa-md column no-wrap">

              <q-tabs v-model="detailTab" dense active-color="primary" indicator-color="primary">
                <q-tab name="hallucinations" icon="visibility" label="Halluzinationsprüfung" />
                <q-tab name="grading" icon="grading" label="Fehlende Aspekte" />
                <q-tab name="ragas" icon="analytics" label="RAGAS-Metriken" />
              </q-tabs>

              <q-separator />

              <q-tab-panels v-model="detailTab" animated class="q-mt-sm">
              <q-tab-panel name="hallucinations">
                <q-spinner v-if="loadingHallucinations"/>
                <div v-else-if="allHallucinations[currentTab]?.statement_details?.length">
                  <ul style="max-height: 40vh; overflow-y: auto;">
                    <li
                      v-for="(stmt, j) in allHallucinations[currentTab].statement_details"
                      :key="'stmt-' + j"
                    >
                      <div class="row items-center">
                        <div>
                          {{ stmt.statement }}
                          <q-badge
                            :color="stmt.grounded === 'yes' ? 'positive' : 'negative'"
                            class="q-ml-sm"
                          >
                            {{ stmt.grounded === 'yes' ? 'Belegt' : 'Nicht belegt' }}
                          </q-badge>
                        </div>
                      </div>

                      <ul v-if="stmt.sources && stmt.sources.length">
                        <li
                          v-for="(src, k) in stmt.sources"
                          :key="'src-' + j + '-' + k"
                          class="text-grey"
                          style="cursor: help;"
                        >
                          {{ src.sentence }}
                          <q-badge class="q-ml-sm">
                            Ähnlichkeit: {{ src.similarity.toFixed(2) }}
                          </q-badge>
                          <q-tooltip
                            class="bg-white shadow-2 text-black"
                            anchor="top middle"
                            self="bottom middle"
                            :offset="[0, 5]"
                          >
                            <div style="max-width: 350px;">
                              <template v-if="src.type === 'image'">
                                <img :src="getThumbnailUrl(src.chunk)" style="max-width: 100%;" />
                                <p class="q-mt-sm"><strong>Bildbeschreibung:</strong><br/>{{ src.sentence }}</p>
                              </template>
                              <template v-else>
                                <p><strong>Quelle:</strong> {{ src.title }} - Seite {{ src.page }}</p>
                                <p v-if="src.chunk"><strong>Chunk:</strong> {{ src.chunk }}</p>
                              </template>
                            </div>
                          </q-tooltip>
                        </li>
                      </ul>
                    </li>
                  </ul>
                </div>
                <div v-else class="text-grey">Keine Aussagen erkannt.</div>
              </q-tab-panel>


                <!-- Grading -->
                <q-tab-panel name="grading">
                  <q-spinner v-if="loadingGrading" size="md" color="primary" class="q-my-md" />
                  <div v-else-if="allGrades[currentTab]?.missing_aspects?.length">
                    <ul>
                      <li v-for="(aspect, i) in allGrades[currentTab].missing_aspects" :key="'aspect-' + i">
                        {{ aspect }}
                      </li>
                    </ul>
                  </div>
                  <div v-else class="text-grey">Keine Bewertung vorhanden.</div>
                </q-tab-panel>

                <!-- RAGAS Metrics -->
                <q-tab-panel name="ragas">
                  <div v-if="allRagasScores[currentTab]">
                    <div v-for="(scores, method) in allRagasScores[currentTab]" :key="method" class="q-mb-md">
                      <div class="text-subtitle2 q-mb-sm text-capitalize">{{ method }} Methode</div>
                      <q-list bordered>
                        <q-item v-if="scores.faithfulness !== undefined && scores.faithfulness !== null">
                          <q-item-section>
                            <q-item-label>Faithfulness</q-item-label>
                          </q-item-section>
                          <q-item-section side>
                            <q-badge :color="scores.faithfulness >= 0.7 ? 'positive' : scores.faithfulness >= 0.5 ? 'warning' : 'negative'">
                              {{ scores.faithfulness.toFixed(3) }}
                            </q-badge>
                          </q-item-section>
                        </q-item>
                        <q-item v-if="scores.answer_relevancy !== undefined && scores.answer_relevancy !== null">
                          <q-item-section>
                            <q-item-label>Answer Relevancy</q-item-label>
                          </q-item-section>
                          <q-item-section side>
                            <q-badge :color="scores.answer_relevancy >= 0.7 ? 'positive' : scores.answer_relevancy >= 0.5 ? 'warning' : 'negative'">
                              {{ scores.answer_relevancy.toFixed(3) }}
                            </q-badge>
                          </q-item-section>
                        </q-item>
                      </q-list>
                    </div>
                  </div>
                  <div v-else class="text-grey">Keine RAGAS-Metriken verfügbar.</div>
                </q-tab-panel>
              </q-tab-panels>
            </q-card>
            
          </q-dialog>

          <!-- Status Info -->
          <div v-if="loading" class="q-mt-md text-grey text-caption">
            {{ currentStatus }}
          </div>
        </div>
    </q-card>
  </q-page>
</template>
<script>
import { ref, watch, onMounted } from 'vue'
import { Notify } from 'quasar'
import { Carousel3d, Slide } from 'vue3-carousel-3d'
import 'vue3-carousel-3d/dist/index.css'
import { api } from 'boot/axios'
import { usePdfStore } from 'stores/pdfStore'
import { useSettingsStore } from 'stores/settingsStore'
import { v4 as uuidv4 } from 'uuid'

export default {
  components: {
    Carousel3d,
    Slide
  },

  data() {
    return {
      question: '',
      answers: [],
      vectorAnswers: [],
      graphAnswers: [],
      hybridAnswers: [],
      allHallucinations: [],
      allGrades: [],
      allRagasScores: [],
      unseenTabs: new Set(),
      currentTab: 0,
      currentStatus: 'Processing...',
      loading: false,
      showResults: false,
      carouselKey: 0,
      eventSource: null,
      pdfStore: usePdfStore(),
      settings: useSettingsStore(),
      showDetails: false,
      detailTab: 'hallucinations',
      loadingHallucinations: true,
      loadingGrading: true,
      chat_id: localStorage.getItem("chat_id") || this.generateChatId(),
    }
  },
  mounted() {
    this.pdfStore.fetchUploadedPdfs()
    this.unwatch = watch(
      () => this.pdfStore.pdfPreviews,
      () => {
        this.carouselKey++
      },
      { deep: true }
    )
  },
  computed: {
    selectedLanguage() {
      return this.settings.selectedLanguage
    }
  },
  beforeUnmount() {
    this.unwatch && this.unwatch()
  },

  methods: {
    getThumbnailUrl(chunkId) {
      return `${api.defaults.baseURL}/verification/pdf-preview/${chunkId.split('_chunk_')[0]}`;
    },
    generateChatId() {
      const id = uuidv4()
      localStorage.setItem("chat_id", id)
      return id
    },
    clearChat() {
      this.chat_id = this.generateChatId();
      localStorage.setItem("chat_id", this.chat_id);
      this.resetState();
    },
    resetState() {
      this.answers = []
      this.vectorAnswers = []
      this.graphAnswers = []
      this.hybridAnswers = []
      this.allHallucinations = []
      this.allGrades = []
      this.allRagasScores = []
      this.unseenTabs = new Set()
      this.currentTab = 0
      this.currentStatus = 'Processing...'
      this.loading = false
      this.showResults = false
      this.loadingHallucinations = true
      this.loadingGrading = true
    },

    selectTab(index) {
      this.currentTab = index
      this.unseenTabs.delete(index)
    },
    decodeDoubleEncodedText(text) {
        const decoded = decodeURIComponent(text);
        return JSON.parse('"' + decoded.replace(/"/g, '\\"') + '"');
    },
    submitQuestion() {
    if (!this.question.trim()) return;

    this.resetState();
    this.loading = true;
    this.showResults = true;

    const lang = this.selectedLanguage;
    const streamUrl = `${api.defaults.baseURL}/verification/stream?question=${encodeURIComponent(this.question)}&language=${lang}&chat_id=${this.chat_id}`;

    this.eventSource = new EventSource(streamUrl);

    this.eventSource.onmessage = async (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status) {
          this.currentStatus = {
            processing: 'Verarbeite Anfrage...',
            complete: 'Verarbeitung abgeschlossen',
            error: 'Fehler aufgetreten'
          }[data.status] || data.status;

          if (data.status === 'complete') {
            this.loading = false;
            this.eventSource?.close();
            if (!this.answers.length) {
              this.answers = ['Keine Antwort generiert. Bitte umformulieren oder erneut versuchen.'];
            }
          }

          if (data.status === 'error') {
            this.resetState();
            throw new Error(data.error || 'Unbekannter Fehler');
          }
        }

        if (data.answer || data.hybrid_answer || data.vector_answer || data.graph_answer) {
          const newIndex = this.answers.length;
          const answer = data.answer || data.hybrid_answer || data.vector_answer || data.graph_answer || '';
          this.answers.push(answer);
          
          if (data.vector_answer) {
            this.vectorAnswers[newIndex] = data.vector_answer;
          }
          if (data.graph_answer) {
            this.graphAnswers[newIndex] = data.graph_answer;
          }
          if (data.hybrid_answer) {
            this.hybridAnswers[newIndex] = data.hybrid_answer;
          }
          
          this.unseenTabs.add(newIndex);
        }

        if (data.hallucination_details || data.check_hallucination) {
          let raw = data.hallucination_details ?? data.check_hallucination
          let parsed = typeof raw === 'string' ? JSON.parse(raw) : raw
          const details = parsed.hallucination_details ?? parsed
          this.allHallucinations.push(
            details && Array.isArray(details.statement_details)
              ? details
              : { statement_details: [] }
          )
          this.loadingHallucinations = false
        }

        if (data.grade_answer) {
          const gradeObj = typeof data.grade_answer === 'string'
            ? JSON.parse(data.grade_answer)
            : data.grade_answer
          this.allGrades.push(gradeObj)
          this.loadingGrading = false
        }

        if (data.ragas_scores || data.ragas_scores_by_method) {
          const ragasData = data.ragas_scores_by_method || (data.ragas_scores ? { hybrid: data.ragas_scores } : {})
          const newIndex = this.allRagasScores.length
          this.allRagasScores[newIndex] = ragasData
        }


      } catch (e) {
        Notify.create({
          type: 'negative',
          message: 'Verarbeitungsfehler',
          caption: e.message || 'Bitte versuchen Sie es später erneut'
        });
        this.eventSource?.close();
        this.resetState();
      }
    };

    this.eventSource.onerror = () => {
      Notify.create({
        type: 'negative',
        message: 'Verbindungsfehler',
        caption: 'Die Verbindung zum Server wurde unterbrochen'
      });
      this.loading = false;
      this.eventSource?.close();
    };
  },


    cancelStream() {
      if (this.eventSource) {
        this.eventSource.close()
        this.eventSource = null
        this.loading = false
        this.resetState()
        this.currentStatus = 'Abgebrochen'
        Notify.create({
          type: 'info',
          message: 'Stream abgebrochen'
        })
      }
    }
  }
}
</script>

<style scoped>
.primary-bg {
  background-color: #5236AB;
}
</style>
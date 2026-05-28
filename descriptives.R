library(lme4)
library(dplyr)
library(stringr)

ch_formula <- "cl_combined ~ n_credit_hours + (1|participant)"
lms_formula <- "cl_combined ~ n_credit_hours + 
              n_forum_discussions + 
              n_forum_discussion_responses + 
              perc_forum_post_with_reply +
              forum_post_avg_wordcount +
              n_assignments + 
              assignments_diff_available_due +
              assignments_due_spread +
              no_forum_use +
              no_assignment_use + 
              no_LMS +
              noLMSandEnroll +
              (1|participant)"
enroll_formula <- "cl_combined ~ n_credit_hours + 
              is_non_letter_grade +
              is_prereq +
              n_students_course +
              course_gpa_mean + 
              course_gpa_sd +
              course_gpa_historic_mean +
              course_gpa_historic_sd +
              (1|participant)"
lms_enroll_formula <- "cl_combined ~ n_credit_hours + 
              n_forum_discussions + 
              n_forum_discussion_responses + 
              perc_forum_post_with_reply +
              forum_post_avg_wordcount +
              n_assignments + 
              assignments_diff_available_due +
              assignments_due_spread +
              no_forum_use +
              no_assignment_use + 
              no_LMS +
              noLMSandEnroll + 
              is_non_letter_grade +
              is_prereq +
              n_students_course +
              course_gpa_mean + 
              course_gpa_sd +
              course_gpa_historic_mean +
              course_gpa_historic_sd +
              (1|participant)"

d <- read.csv('training-data.csv')

run_models <- function(outcome='cl_combined') {
   d_model <- d %>% mutate_if(is.numeric, scale)
   m_ch <- lmer(ch_formula %>% str_replace('cl_combined', outcome), d_model)
   m_lms <- lmer(lms_formula %>% str_replace('cl_combined', outcome), d_model)
   m_enroll <- lmer(enroll_formula %>% str_replace('cl_combined', outcome), d_model)
   m_lms_enroll <- lmer(lms_enroll_formula %>% str_replace('cl_combined', outcome), d_model)  
   r2 <- rbind(
      MuMIn::r.squaredGLMM(m_ch) %>% as.data.frame() %>% mutate(model = 'CH', outcome=outcome) %>% select(model, outcome, everything()),
      MuMIn::r.squaredGLMM(m_lms) %>% as.data.frame() %>% mutate(model = 'CH+LMS', outcome=outcome) %>% select(model, outcome, everything()),
      MuMIn::r.squaredGLMM(m_enroll) %>% as.data.frame() %>% mutate(model = 'CH+ENR', outcome=outcome) %>% select(model, outcome, everything()),
      MuMIn::r.squaredGLMM(m_lms_enroll) %>% as.data.frame() %>% mutate(model = 'CH+LMS+ENR', outcome=outcome) %>% select(model, outcome, everything())
   )
   return(r2)
}

rbind(
    run_models('tl1'),
    run_models('me'),
    run_models('ps'),
    run_models('cl_combined')
)

cor.test(d$tl1, d$tl_manage)#$conf.int
cor.test(d$me, d$me_manage)#$conf.int
cor.test(d$ps, d$ps_manage)#$conf.int

d$tl_manage %>% mean(na.rm=TRUE)
d$tl_manage %>% sd(na.rm=TRUE)
d$me_manage %>% mean(na.rm=TRUE)
d$me_manage %>% sd(na.rm=TRUE)
d$ps_manage %>% mean(na.rm=TRUE)
d$ps_manage %>% sd(na.rm=TRUE)

d %>% select(tl1, me, ps) %>% cor(use='pairwise.complete.obs')
